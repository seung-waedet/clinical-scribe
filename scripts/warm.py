"""Wake the demo's GPU services before a meeting, and keep them up for a fixed window.

    uv run python -m scripts.warm --minutes 60   # run ~15 min before the demo
    uv run python -m scripts.warm --off          # end the window early

MedGemma takes about 5 minutes to start from cold; Whisper about 1. Cost while warm is about
$2.75/hour (L40S + L4). The window ends by itself, so a forgotten demo cannot run up a bill.
"""

import argparse
import time

import modal

from services.ops.modal_app import APP_NAME, MAX_MINUTES, set_min_containers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--off", action="store_true")
    args = ap.parse_args()
    if args.off:
        set_min_containers(0)
        print("Warm window ended. Services scale to zero after their idle timeout.")
        return
    minutes = max(1, min(args.minutes, MAX_MINUTES))
    modal.Function.from_name(APP_NAME, "keep_warm").spawn(minutes)
    print(f"Warming Whisper and MedGemma for {minutes} min (about ${2.75 * minutes / 60:.2f}).")
    # Wait until MedGemma answers, so "ready" means ready, not "requested".
    from services.llm.client import ModalChatClient, chat_request

    client, t0 = ModalChatClient(), time.time()
    client.chat(chat_request(client.model, [{"role": "user", "content": "Reply OK."}], max_tokens=4))
    url = modal.Function.from_name("clinical-scribe-web", "web").get_web_url()
    print(f"Ready after {time.time() - t0:.0f} s. Demo: {url}")


if __name__ == "__main__":
    main()
