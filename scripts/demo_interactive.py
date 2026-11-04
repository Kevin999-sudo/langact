"""Interactive language-control demo for the full parser -> goal -> policy pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from langact.envs.fetch_tasks import make_env
from langact.envs.language_templates import ALL_RELATIONS, SPECS
from langact.envs.state_perturbations import get_spec
from langact.eval.policy_eval import load_policy
from langact.policies.relation_parser import (
    DEPTHS,
    HORIZONTALS,
    RelationGoalGrid,
    RelationParser,
    compose_relation,
)
from langact.policies.text_encoder import TextVocabulary

DEFAULT_POLICIES = {
    "reach": Path("checkpoints/reach_bc.pt"),
    "push": Path("checkpoints/push_dagger.pt"),
    "pick_place": Path("checkpoints/pick_place_bc.pt"),
}


def font(size: int = 16):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label_frame(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 72), fill=(20, 20, 20))
    y = 8
    for line in lines:
        draw.text((10, y), line[:90], fill=(240, 240, 240), font=font(15))
        y += 20
    return np.asarray(image)


def load_relation_parser(checkpoint_path: Path) -> tuple[RelationParser, TextVocabulary]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    vocab = TextVocabulary.from_dict(checkpoint["vocab"])
    parser = RelationParser(
        vocab_size=vocab.size,
        hidden_dim=checkpoint["config"]["hidden_dim"],
    )
    parser.load_state_dict(checkpoint["model_state"])
    parser.eval()
    return parser, vocab


@torch.no_grad()
def parse_instruction(
    instruction: str,
    relation_parser: RelationParser,
    parser_vocab: TextVocabulary,
) -> tuple[str | None, str, str, float]:
    key = instruction.strip().lower()
    if key in ALL_RELATIONS:
        depth, horizontal = key.split("-", maxsplit=1) if "-" in key else (
            ("center", key) if key in {"left", "right"} else (key, "center")
        )
        return key, depth, horizontal, 1.0

    text = torch.from_numpy(parser_vocab.encode(instruction)).unsqueeze(0)
    depth_logits, horizontal_logits = relation_parser(text)
    depth_probs = torch.softmax(depth_logits, dim=-1)[0]
    horizontal_probs = torch.softmax(horizontal_logits, dim=-1)[0]
    depth_index = int(depth_logits.argmax(dim=-1)[0])
    horizontal_index = int(horizontal_logits.argmax(dim=-1)[0])
    depth = DEPTHS[depth_index]
    horizontal = HORIZONTALS[horizontal_index]
    relation = compose_relation(depth, horizontal)
    confidence = float(depth_probs[depth_index] * horizontal_probs[horizontal_index])
    return relation, depth, horizontal, confidence


def print_examples(task: str) -> None:
    template = SPECS[task].templates[0]
    print(f"Examples for {task}:")
    for relation in ALL_RELATIONS:
        print(f"  {template.format(relation=relation)}")
    print('Commands: "help", "seed 100000", "perturbation moderate", "exit"')


def run_episode(
    *,
    instruction: str,
    relation: str,
    depth: str,
    horizontal: str,
    goal: np.ndarray,
    policy,
    policy_vocab: TextVocabulary,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    task: str,
    seed: int,
    max_steps: int,
    perturbation: str,
    trivial_threshold: float,
    no_goal: bool,
    report_every: int,
    save_gif: Path | None,
    render_window: bool,
) -> tuple[bool, int, int, list[np.ndarray]]:
    render_mode = "human" if render_window else "rgb_array" if save_gif else None
    last_error: Exception | None = None

    for offset in range(20):
        current_seed = seed + offset
        try:
            env = make_env(
                task,
                mask_goal=True,
                seed=current_seed,
                max_episode_steps=max_steps,
                perturbation=perturbation,
                render_mode=render_mode,
            )
        except Exception as exc:
            print(f"  env error: {exc}")
            return False, 0, current_seed, []

        try:
            obs, _ = env.reset(seed=current_seed)
            env.set_goal(goal)
            achieved = np.asarray(env.last_achieved_goal, dtype=np.float32)
            initial_distance = float(np.linalg.norm(achieved - goal))
            if initial_distance < trivial_threshold:
                print(f"  seed {current_seed}: trivial start, trying next seed")
                continue

            policy_text = torch.from_numpy(policy_vocab.encode(instruction)).unsqueeze(0)
            if no_goal:
                goal_tensor = torch.zeros((1, 3), dtype=torch.float32)
            else:
                goal_vector = (goal - obs_mean[:3]) / obs_std[:3]
                goal_tensor = torch.from_numpy(goal_vector.astype(np.float32)).unsqueeze(0)
            prev_action = torch.zeros((1, policy.action_dim), dtype=torch.float32)

            success = False
            steps = 0
            frames: list[np.ndarray] = []
            parsed = f"parsed: {relation} ({depth}/{horizontal})"
            if render_mode == "human":
                env.render()
            if save_gif:
                frames.append(label_frame(env.render(), [instruction, parsed, "step 0"]))

            print(f"  step   0 dist={initial_distance:.3f}")
            while steps < max_steps:
                normalized = ((obs - obs_mean) / obs_std).astype(np.float32)
                chunk = policy.act(
                    torch.from_numpy(normalized).unsqueeze(0),
                    policy_text,
                    goal_tensor,
                    prev_action,
                    deterministic=True,
                )[0].cpu().numpy()

                for action in chunk:
                    action = np.asarray(action, dtype=np.float32)
                    obs, _, terminated, truncated, info = env.step(action)
                    prev_action = torch.from_numpy(action).unsqueeze(0)
                    steps += 1

                    achieved = np.asarray(env.last_achieved_goal, dtype=np.float32)
                    distance = float(np.linalg.norm(achieved - goal))
                    if report_every and steps % report_every == 0:
                        print(f"  step {steps:3d} dist={distance:.3f}", flush=True)
                    if render_mode == "human":
                        env.render()
                    if save_gif:
                        frames.append(label_frame(env.render(), [instruction, parsed, f"step {steps}"]))

                    if bool(info.get("is_success", env.is_success)):
                        success = True
                    if terminated or truncated or steps >= max_steps:
                        break

                if success or terminated or truncated:
                    break

            if save_gif:
                final_frame = frames[-1] if frames else env.render()
                result = "SUCCESS" if success else "FAIL"
                frames.append(label_frame(final_frame, [instruction, parsed, f"RESULT: {result} ({steps} steps)"]))

            return success, steps, current_seed, frames
        except Exception as exc:
            last_error = exc
        finally:
            env.close()

    if last_error is not None:
        print(f"  episode error: {last_error}")
    return False, 0, seed, []


def save_gif(path: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio.v2 as imageio

    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, duration=1.0 / fps, loop=0)
    print(f"  saved GIF: {path} ({len(frames)} frames)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Type instructions and run the language-conditioned Fetch policy.")
    parser.add_argument("--task", choices=sorted(DEFAULT_POLICIES), default="pick_place")
    parser.add_argument("--policy-checkpoint", type=Path, default=None)
    parser.add_argument("--parser-checkpoint", type=Path, default=Path("checkpoints/shared_relation_parser.pt"))
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--trivial-threshold", type=float, default=0.08)
    parser.add_argument("--perturbation", default="nominal", choices=("nominal", "moderate", "severe"))
    parser.add_argument("--no-goal", action="store_true", help="zero the language-derived goal vector")
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--report-every", type=int, default=10, help="print rollout progress every N steps")
    parser.add_argument("--render-window", action="store_true", help="open a live MuJoCo window while running")
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    gif_path = None
    if args.render_window and args.save_gif:
        print("--render-window and --save-gif cannot both be used; opening the live MuJoCo window")
    elif args.save_gif:
        gif_path = args.save_gif

    get_spec(args.perturbation)
    policy_path = args.policy_checkpoint or DEFAULT_POLICIES[args.task]
    policy, policy_vocab, obs_mean, obs_std, _ = load_policy(policy_path)
    relation_parser, parser_vocab = load_relation_parser(args.parser_checkpoint)
    relation_goals = {
        relation: np.asarray(goal, dtype=np.float32)
        for relation, goal in RelationGoalGrid.build(args.task).goals.items()
    }

    print("LangAct interactive demo")
    print(f"  task: {args.task}")
    print(f"  policy: {policy_path}")
    print(f"  parser: {args.parser_checkpoint}")
    print(f"  perturbation: {args.perturbation}")
    print(f"  language-derived goal: {'zeroed' if args.no_goal else 'enabled'}")
    print('Type an English instruction, "help", or "exit".')

    seed = args.seed
    while True:
        try:
            raw = input("instruction> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue

        lowered = raw.lower()
        if lowered in {"exit", "quit", "q"}:
            break
        if lowered == "help":
            print_examples(args.task)
            continue
        if lowered.startswith("seed "):
            try:
                seed = int(raw.split(None, 1)[1])
                print(f"next seed: {seed}")
            except ValueError:
                print("usage: seed 100000")
            continue

        relation, depth, horizontal, confidence = parse_instruction(raw, relation_parser, parser_vocab)
        if relation is None:
            print("No spatial relation was inferred. Try 'put the block on the back-right target'.")
            continue

        print(f"parsed relation: {relation} ({depth}/{horizontal}), confidence: {confidence:.1%}")
        if confidence < args.min_confidence:
            print("low parser confidence; showing the behavior the current parser selected")

        goal = relation_goals[relation]
        print(f"language-derived goal: {np.array2string(goal, precision=3, suppress_small=True)}")
        success, steps, used_seed, frames = run_episode(
            instruction=raw,
            relation=relation,
            depth=depth,
            horizontal=horizontal,
            goal=goal,
            policy=policy,
            policy_vocab=policy_vocab,
            obs_mean=obs_mean,
            obs_std=obs_std,
            task=args.task,
            seed=seed,
            max_steps=args.max_steps,
            perturbation=args.perturbation,
            trivial_threshold=args.trivial_threshold,
            no_goal=args.no_goal,
            report_every=args.report_every,
            save_gif=gif_path,
            render_window=args.render_window,
        )
        result = "SUCCESS" if success else "FAIL"
        print(f"result: {result} in {steps} steps (seed {used_seed})")
        if gif_path:
            save_gif(gif_path, frames, args.fps)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
