#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <cmath>
#include <mutex>

State_RLBase::State_RLBase(int state_mode, std::string state_string)
: FSMState(state_mode, state_string) 
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );

    // Subscribe to upper-body (arm) targets published by the IL / GR00T policy on
    // a dedicated topic (reuses the LowCmd_ IDL, so no new message type). If no
    // message arrives within the timeout the arms fall back to the carry pose.
    arm_sub_ = std::make_shared<unitree::robot::g1::subscription::LowCmd>("rt/arm_targets");
    arm_sub_->set_timeout_ms(200);
}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    auto & jmap = env->robot->data.joint_ids_map;
    auto & qdef = env->robot->data.default_joint_pos;
    const int n = (int)jmap.size();
    const int n_lower = (int)action.size();
    const int n_arm = n - n_lower;

    // One-time init of the ramp buffer to the default (carry) arm pose.
    if (!arm_ramp_init_) {
        arm_q_applied_.assign(n_arm, 0.0f);
        for (int k = 0; k < n_arm; ++k) arm_q_applied_[k] = (float)qdef[n_lower + k];
        arm_ramp_init_ = true;
    }

    // run() is called at ~1 kHz (CtrlFSM), so use a wall-clock dt for the ramp.
    const auto now = std::chrono::steady_clock::now();
    const float dt = arm_first_run_
        ? (float)env->step_dt
        : std::chrono::duration<float>(now - arm_last_tp_).count();
    arm_last_tp_ = now;
    arm_first_run_ = false;
    // "Active" = an IL (GR00T) message arrived within the subscriber timeout.
    const bool arm_active = !arm_sub_->isTimeout();

    // Asymmetric ramp rate. While the IL stream is live, track it quickly (GR00T
    // already velocity-limits its own output, so this is essentially transparent).
    // When the stream STOPS (e.g. the GR00T server is killed) return to the carry
    // pose GENTLY so the hand / Dex3 fingers are not flung into anything -- this is
    // the finger-safe return. Tune ARM_RATE_RETURN for slower/faster homing.
    const float ARM_RATE_ACTIVE = 20.0f;  // rad/s, transparent tracking of IL
    const float ARM_RATE_RETURN = 0.7f;   // rad/s, gentle homing to carry pose
    const float max_step = (arm_active ? ARM_RATE_ACTIVE : ARM_RATE_RETURN) * dt;

    // Snapshot the IL arm command once (the DDS callback writes msg_ on another
    // thread).
    std::vector<float> il_q(n_arm), il_kp(n_arm), il_kd(n_arm), il_tau(n_arm);
    if (arm_active) {
        std::lock_guard<std::mutex> lock(arm_sub_->mutex_);
        for (int k = 0; k < n_arm; ++k) {
            const int motor = (int)jmap[n_lower + k];
            il_q[k]   = arm_sub_->msg_.motor_cmd()[motor].q();
            il_kp[k]  = arm_sub_->msg_.motor_cmd()[motor].kp();
            il_kd[k]  = arm_sub_->msg_.motor_cmd()[motor].kd();
            il_tau[k] = arm_sub_->msg_.motor_cmd()[motor].tau();
        }
    }

    for (int i = 0; i < n; ++i) {
        const int motor = (int)jmap[i];
        if (i < n_lower) {
            // Lower body: RL policy.
            lowcmd->msg_.motor_cmd()[motor].q() = action[i];
            continue;
        }
        // Arm joint: follow IL target when live, else hold the carry pose.
        const int k = i - n_lower;
        const float target = arm_active ? il_q[k] : (float)qdef[i];
        const float err = target - arm_q_applied_[k];
        if (std::fabs(err) <= max_step) arm_q_applied_[k] = target;
        else arm_q_applied_[k] += std::copysign(max_step, err);

        lowcmd->msg_.motor_cmd()[motor].q() = arm_q_applied_[k];
        lowcmd->msg_.motor_cmd()[motor].dq() = 0;
        if (arm_active) {
            lowcmd->msg_.motor_cmd()[motor].kp() = il_kp[k];
            lowcmd->msg_.motor_cmd()[motor].kd() = il_kd[k];
            lowcmd->msg_.motor_cmd()[motor].tau() = il_tau[k];
        } else {
            lowcmd->msg_.motor_cmd()[motor].tau() = 0;
        }
    }
}