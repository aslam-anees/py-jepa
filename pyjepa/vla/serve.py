"""Serve one trusted local VLA to Studio on loopback, with no actuator connections."""

import argparse


def policy_server(policy, *, cameras=None):
    from vla_eval.model_servers.predict import PredictModelServer

    class Server(PredictModelServer):
        def predict(self, obs, row):
            frames = obs["images"]
            instruction = obs["task_description"]
            if cameras is None:
                if len(frames) != 1:
                    raise ValueError("Expected a single RGB camera")
                action = policy.predict(next(iter(frames.values())), instruction)
            else:
                if set(frames) != set(cameras) or "state" not in obs:
                    raise ValueError(f"Provide state and camera keys {list(cameras)}")
                action = policy.predict(frames, instruction, state=obs["state"])
            return {"actions": action}

    return Server(max_rows=1)


def main():
    from vla_eval.model_servers.serve import serve

    from .pretrained import FineARTVLA, OpenVLA

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("openvla", "fineart", "reach"))
    parser.add_argument("--path")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--trust-code", action="store_true", help="Allow reviewed Python code from the checkpoint"
    )
    args = parser.parse_args()
    if args.model == "reach":
        from .reach import train

        policy, _ = train()
    else:
        if not args.path or not args.trust_code:
            parser.error("Review the checkpoint code and pass --path and --trust-code")
        cls = OpenVLA if args.model == "openvla" else FineARTVLA
        policy = cls(args.path, device=args.device, trust_code=True)
    serve(policy_server(policy, cameras=getattr(policy, "cameras", None)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
