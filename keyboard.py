"""keyboard_to_wireless.py — keyboard → rt/wirelesscontroller DDS publisher.

Keys:
  1           : F1 pulse (Passive → FixStand)
  2           : F2 pulse (FixStand → Velocity, policy active)
  Enter       : start pulse (any state → Passive, soft e-stop)
  W / S       : vx forward / backward       (ly)
  A / D       : vy left / right             (lx)
  Q / E       : wz yaw left / right         (rx)
  Space       : zero stick velocities
  O           : stand      → ry = 0.74
  P           : squat      → ry = 0.15
  Y           : half-squat → ry = 0.60
  X           : X button pulse → toggle right elbow
  H           : B button pulse → toggle left elbow
  Ctrl-C      : quit
"""
import time, threading, sys, termios, tty, select
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__WirelessController_

# NETWORK_IFACE = "enp132s0"
NETWORK_IFACE = "lo"
PUBLISH_HZ = 100

VX_MAX = 0.4
VY_MAX = 0.3
WZ_MAX = 0.6
RY_STAND = 0.74   # Run-7 trained max (HOMIE standing height; slightly-bent knees
                  # for stability). Must NOT exceed the trained max or the policy
                  # gets an out-of-distribution command and won't stand cleanly.
RY_SQUAT = 0.15   # Run-7 trained min base height (deep floor-picking squat)
RY_MID   = 0.60   # half-squat (60 cm) = the walk-band floor, so it can walk from here

# Bit positions — verified uint16-safe
KEY_START = 1 << 2   # bit 2
KEY_F1    = 1 << 6   # bit 6
KEY_F2    = 1 << 7   # bit 7
KEY_Y     = 1 << 11   # bit 3 — Y button
KEY_X     = 1 << 10   # bit 2 — X button
KEY_B     = 1 << 9   # bit 1 — B button
KEY_A     = 1 << 8   # bit 0 — A button

PULSE_FRAMES = 15

state = {
    "lx": 0.0, "ly": 0.0, "rx": 0.0,
    "ry": RY_STAND,
    "pulse_bits": 0,
    "pulse_remaining": 0,
    "running": True,
}
lock = threading.Lock()

def fire_pulse(bits, label):
    with lock:
        state["pulse_bits"] |= bits      # OR with existing bits
        state["pulse_remaining"] = max(state["pulse_remaining"], PULSE_FRAMES)
    print(f"  [{label}]")

def keyboard_loop():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print("Keyboard publisher running.")
        print("  1=F1(FixStand)  2=F2(Velocity)  Enter=Passive")
        print("  WASD=move  Q/E=yaw  Space=stop  O=stand  P=squat")
        print("  O=stand(0.74)  P=squat(0.15)  Y=half-squat(0.60)")
        print("  Ctrl-C=quit")
        print(f"  initial ry = {RY_STAND:.2f}\n")
        while state["running"]:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not r:
                continue
            ch = sys.stdin.read(1)
            low = ch.lower()

            # Velocity / height
            if   low == 'w':
                state["ly"] = VX_MAX;   print(f"  [W] ly={VX_MAX:+.2f}")
            elif low == 's':
                state["ly"] = -VX_MAX;  print(f"  [S] ly={-VX_MAX:+.2f}")
            elif low == 'a':
                state["lx"] = -VY_MAX;  print(f"  [A] lx={-VY_MAX:+.2f}")
            elif low == 'd':
                state["lx"] = VY_MAX;   print(f"  [D] lx={VY_MAX:+.2f}")
            elif low == 'q':
                state["rx"] = -WZ_MAX;  print(f"  [Q] rx={-WZ_MAX:+.2f}")
            elif low == 'e':
                state["rx"] = WZ_MAX;   print(f"  [E] rx={WZ_MAX:+.2f}")
            elif low == ' ':
                with lock:
                    state["lx"] = state["ly"] = state["rx"] = 0.0
                print("  [SPACE] zero velocity")
            elif low == 'y':
                state["ry"] = RY_MID
                print(f"  [Y] HALF-SQUAT  ry={RY_MID:.2f}")
            elif low == 'b':
                fire_pulse(KEY_B, "B → close arm pose")

            elif low == 'o':
                state["ry"] = RY_STAND
                print(f"  [O] STAND  ry={RY_STAND:.2f}")  # ry in [RY_SQUAT, RY_STAND]
            elif low == 'p':
                state["ry"] = RY_SQUAT
                print(f"  [P] SQUAT  ry={RY_SQUAT:.2f}")

            # In your keyboard loop, map keys to buttons:
            elif low == 'x':
                fire_pulse(KEY_X, "X → Loop")
            elif low == 'a':
                fire_pulse(KEY_A, "A → Loop")


            # FSM transitions
            elif ch == '1':
                fire_pulse(KEY_F1, "1 → F1 (FixStand)")
            elif ch == '2':
                fire_pulse(KEY_F2, "2 → F2 (Velocity)")
            elif ch in ('\r', '\n'):
                fire_pulse(KEY_START, "Enter → Passive")

            elif ch == '\x03':
                state["running"] = False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def main():
    ChannelFactoryInitialize(0, NETWORK_IFACE)
    pub = ChannelPublisher("rt/wirelesscontroller", WirelessController_)
    pub.Init()

    t = threading.Thread(target=keyboard_loop, daemon=True)
    t.start()

    period = 1.0 / PUBLISH_HZ
    try:
        while state["running"]:
            msg = unitree_go_msg_dds__WirelessController_()
            with lock:
                msg.lx = state["lx"]
                msg.ly = state["ly"]
                msg.rx = state["rx"]
                msg.ry = state["ry"]
                msg.keys = state["pulse_bits"]
                if state["pulse_remaining"] > 0:
                    state["pulse_remaining"] -= 1
                else:
                    state["pulse_bits"] = 0
            pub.Write(msg)
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    state["running"] = False
    time.sleep(0.2)
    print("\nStopped.")

if __name__ == "__main__":
    main()



#     REGISTER_OBSERVATION(squat_height)
# {
#     auto & joystick = env->robot->data.joystick;

#     // Read raw user target from ry
#     float h_target = joystick->ry();
#     static int counter = 0;
#     if (++counter % 50 == 0) {   // print every 50 ticks
#         spdlog::info("squat_height: ry={:.3f} ly={:.3f} lx={:.3f} rx={:.3f}",
#                      h_target, joystick->ly(), joystick->lx(), joystick->rx());
#     }
#     if (h_target < 0.20f || h_target > 1.00f) h_target = 0.78f;

#     // Override to standing if any locomotion commanded
#     const float DEAD = 0.05f;
#     if (std::fabs(joystick->ly()) > DEAD ||
#         std::fabs(joystick->lx()) > DEAD ||
#         std::fabs(joystick->rx()) > DEAD) {
#         h_target = 0.78f;
#     }

#     // Velocity-limited ramp toward target
#     const float RATE = 0.20f;                   // m/s — tune this
#     float err = h_target - env->squat_height_cmd;
#     float max_step = RATE * env->step_dt;       // step_dt is usually 0.02
#     if (std::fabs(err) <= max_step) {
#         env->squat_height_cmd = h_target;
#     } else {
#         env->squat_height_cmd += std::copysign(max_step, err);
#     }

#     return std::vector<float>{ env->squat_height_cmd };
# }