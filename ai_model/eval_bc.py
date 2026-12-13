import os
import time
import numpy as np

from config import Config
from sac_agent import SACAgent
from server_api import UnrealCommunicationAPI

TAKEOFF_ASSIST_STEPS = 18


def main():
    agent = SACAgent(state_dim=Config.STATE_DIM, action_dim=Config.ACTION_DIM)
    ckpt_file = os.path.join(Config.CHECKPOINT_DIR, "sac_checkpoint.pt")
    agent.load_models(Config.CHECKPOINT_DIR)
    print(f"🧪 [BC 단독 검증] 학습 OFF / 확정적 정책(evaluate=True) 실행: {ckpt_file}")

    api = UnrealCommunicationAPI()
    api.clear_bin_files()
    ignition_delay = getattr(Config, "IGNITION_DELAY_SEC", 1.6)

    try:
        while True:
            api.reset_episode_tracker()
            while True:
                try:
                    state, _, done, _ = api.read_next_state(timeout=2.0)
                    if not done:
                        break
                except TimeoutError:
                    print("⏳ UE5 .bin 패킷 대기 중...")

            start_t = time.time()
            ignited = False
            post_ignite = 0
            steps = 0
            ep_reward = 0.0

            while True:
                ignite_now = False
                if not ignited and (time.time() - start_t) >= ignition_delay:
                    ignite_now = True
                    ignited = True
                    post_ignite = 0

                action = agent.select_action(state, evaluate=True)
                if ignited and post_ignite < TAKEOFF_ASSIST_STEPS:
                    action[0] = max(float(action[0]), 0.5)

                action[3:] = 0.0
                api.send_action(action, ignite=ignite_now, reset=False, lock_attitude=True)

                try:
                    next_state, reward, done, info = api.read_next_state(timeout=1.5)
                except TimeoutError:
                    break

                steps += 1
                ep_reward += reward
                if ignited:
                    post_ignite += 1

                if steps % 40 == 0:
                    a_str = ", ".join(f"{v:+.2f}" for v in action[:6])
                    obst_max = float(np.max(state[35:59]))
                    print(
                        f"   step {steps:4d} | Goal:{state[12]*1100.0:5.0f}m | "
                        f"relYZ:({state[13]:+.2f},{state[14]:+.2f}) | "
                        f"obst={obst_max:.2f} | act[Up,R,Fwd,Roll,P,Y]=[{a_str}]"
                    )

                if done:
                    status = "🎯 목표 도달" if info.get("success") else f"💥 종료(code={info.get('done_code')})"
                    print(f"[Eval] {status} | Steps: {steps} | EpReward: {ep_reward:.2f}\n")
                    break

                state = next_state
    except KeyboardInterrupt:
        print("\n🛑 검증 종료")


if __name__ == "__main__":
    main()