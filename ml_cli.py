"""GPU-capable self-play training and benchmarking for Classic Barricade."""

from __future__ import annotations

import argparse
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from barricade_game import (
    ACTION_COUNT,
    Action,
    GameState,
    apply_action,
    encode_action,
    encode_state,
    legal_actions,
    legal_action_indices,
    shortest_distance,
)

DEFAULT_CHECKPOINT = Path("models") / "barricade_dqn.pt"
INPUT_PLANES = 8
BOARD_SIZE = 9
NETWORK_CHANNELS = 64
RESIDUAL_BLOCKS = 5
SEARCH_PLIES = 5
SEARCH_BEAM_WIDTH = 8
SEARCH_DISCOUNT = 0.9
SEARCH_Q_WEIGHT = 0.1
SEARCH_MOVE_BONUS = 0.02
SEARCH_WIN_SCORE = 1000.0
WALL_RESOURCE_WEIGHT = 1.0
PATH_REWARD_WEIGHT = 0.1
STEP_REWARD_PENALTY = 0.01


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = F.relu(self.conv1(inputs))
        return F.relu(inputs + self.conv2(residual))


class QNetwork(nn.Module):
    def __init__(
        self,
        channels: int = NETWORK_CHANNELS,
        residual_blocks: int = RESIDUAL_BLOCKS,
    ) -> None:
        super().__init__()
        if channels <= 0 or residual_blocks <= 0:
            raise ValueError("Network channels and residual block count must be positive.")
        self.stem = nn.Conv2d(INPUT_PLANES, channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(residual_blocks))
        )
        self.move_head = nn.Conv2d(channels, 1, kernel_size=1)
        self.wall_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, kernel_size=1),
        )

    def forward(self, states: Tensor) -> Tensor:
        features = self.blocks(F.relu(self.stem(states)))
        moves = self.move_head(features).flatten(start_dim=1)
        wall_features = F.avg_pool2d(features, kernel_size=2, stride=1)
        walls = self.wall_head(wall_features)
        horizontal = walls[:, 0].flatten(start_dim=1)
        vertical = walls[:, 1].flatten(start_dim=1)
        return torch.cat((moves, horizontal, vertical), dim=1)


@dataclass(frozen=True, slots=True)
class Experience:
    state: bytes
    action: int
    reward: float
    next_state: bytes
    next_actions: tuple[int, ...]
    done: bool


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but this PyTorch installation cannot access it. "
                "Install a CUDA-enabled PyTorch build or use --device cpu."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA: {torch.cuda.get_device_name(device)} (runtime {torch.version.cuda})"
    return "CPU (CUDA unavailable or disabled)"


def _tensor_states(states: Sequence[bytes], device: torch.device) -> Tensor:
    flat = torch.frombuffer(bytearray(b"".join(states)), dtype=torch.uint8)
    return (
        flat.view(-1, INPUT_PLANES, BOARD_SIZE, BOARD_SIZE)
        .to(device=device, dtype=torch.float32)
        .div_(255.0)
    )


def rank_actions(
    model: QNetwork,
    state: GameState,
    actions: list[Action],
    device: torch.device,
) -> list[tuple[Action, float]]:
    if not actions:
        return []

    encoded_actions = legal_action_indices(state, actions)
    with torch.inference_mode():
        q_values = model(_tensor_states([encode_state(state)], device))[0]
        scores = q_values[encoded_actions].cpu().tolist()
    return sorted(
        zip(actions, scores),
        key=lambda item: item[1],
        reverse=True,
    )


def _select_action(
    model: QNetwork,
    state: GameState,
    actions: list[Action],
    device: torch.device,
    rng: random.Random,
    epsilon: float,
) -> Action:
    if rng.random() < epsilon:
        return rng.choice(actions)

    encoded_actions = legal_action_indices(state, actions)
    with torch.inference_mode():
        q_values = model(_tensor_states([encode_state(state)], device))[0]
        legal_values = q_values[encoded_actions]
        best_value = legal_values.max()
        best_positions = torch.isclose(
            legal_values, best_value, rtol=0.0, atol=1e-6
        ).nonzero().flatten().tolist()
    selected_index = encoded_actions[rng.choice(best_positions)]
    return next(
        action
        for action in actions
        if encode_action(action, state.current_player) == selected_index
    )


def _train_batch(
    online: QNetwork,
    target: QNetwork,
    optimizer: torch.optim.Optimizer,
    experiences: list[Experience],
    device: torch.device,
    gamma: float,
) -> Tensor:
    states = _tensor_states([item.state for item in experiences], device)
    next_states = _tensor_states([item.next_state for item in experiences], device)
    actions = torch.tensor(
        [item.action for item in experiences], dtype=torch.long, device=device
    )
    rewards = torch.tensor(
        [item.reward for item in experiences], dtype=torch.float32, device=device
    )
    done = torch.tensor(
        [item.done for item in experiences], dtype=torch.float32, device=device
    )

    current_q = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    legal_mask = torch.zeros((len(experiences), ACTION_COUNT), dtype=torch.bool)
    for row, item in enumerate(experiences):
        if item.next_actions:
            legal_mask[row, list(item.next_actions)] = True
    legal_mask = legal_mask.to(device=device)

    with torch.no_grad():
        online_next = online(next_states).masked_fill(~legal_mask, -torch.inf)
        best_next = online_next.argmax(dim=1, keepdim=True)
        target_next = target(next_states).gather(1, best_next).squeeze(1)
        # The shared policy values the next, opposing player's best response.
        expected_q = rewards - gamma * (1.0 - done) * target_next

    loss = F.smooth_l1_loss(current_q, expected_q)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), max_norm=1.0)
    optimizer.step()
    return loss.detach()


def _potential(state: GameState, player: int) -> float:
    return (
        shortest_distance(state, 1 - player)
        - shortest_distance(state, player)
        + WALL_RESOURCE_WEIGHT
        * (state.walls_left[player] - state.walls_left[1 - player])
    )


def _path_action_score(
    state: GameState,
    next_state: GameState,
    action: Action,
    player: int,
    own_before: int,
    opponent_before: int,
) -> float:
    if next_state.winner is not None:
        return SEARCH_WIN_SCORE if next_state.winner == player else -SEARCH_WIN_SCORE

    own_after = shortest_distance(next_state, player)
    opponent_after = shortest_distance(next_state, 1 - player)
    score = own_before - own_after + opponent_after - opponent_before
    resource_before = state.walls_left[player] - state.walls_left[1 - player]
    resource_after = (
        next_state.walls_left[player] - next_state.walls_left[1 - player]
    )
    score += WALL_RESOURCE_WEIGHT * (resource_after - resource_before)
    if action.kind == "move":
        score += SEARCH_MOVE_BONUS
    return score


def _search_candidates(
    model: QNetwork,
    state: GameState,
    actions: list[Action],
    device: torch.device,
    beam_width: int,
    *,
    score_all: bool,
    ranked_actions: list[tuple[Action, float]] | None = None,
) -> list[tuple[Action, float, GameState]]:
    player = state.current_player
    own_before = shortest_distance(state, player)
    opponent_before = shortest_distance(state, 1 - player)
    ranked = (
        ranked_actions
        if ranked_actions is not None
        else rank_actions(model, state, actions, device)
    )
    if not score_all:
        selected = ranked[: beam_width * 2]
        selected_actions = {action for action, _ in selected}
        selected.extend(
            (action, q_value)
            for action, q_value in ranked
            if action.kind == "move" and action not in selected_actions
        )
        ranked = selected

    candidates: list[tuple[Action, float, GameState]] = []
    for action, q_value in ranked:
        next_state = apply_action(state, action, validate=False)
        path_score = _path_action_score(
            state, next_state, action, player, own_before, opponent_before
        )
        search_score = (
            path_score
            if next_state.winner is not None
            else path_score + SEARCH_Q_WEIGHT * q_value
        )
        candidates.append((action, search_score, next_state))

    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[:beam_width]


def choose_action_with_lookahead(
    model: QNetwork,
    state: GameState,
    actions: list[Action],
    device: torch.device,
    rng: random.Random,
    plies: int = SEARCH_PLIES,
    beam_width: int = SEARCH_BEAM_WIDTH,
) -> tuple[
    Action,
    float,
    list[tuple[Action, float]],
    list[tuple[Action, float]],
]:
    if not actions:
        raise ValueError("Cannot search a state with no legal actions.")
    if plies <= 0 or beam_width <= 0:
        raise ValueError("Search plies and beam width must be positive.")

    root_player = state.current_player
    root_ranked = rank_actions(model, state, actions, device)
    first_candidates = _search_candidates(
        model,
        state,
        actions,
        device,
        beam_width,
        score_all=True,
        ranked_actions=root_ranked,
    )
    scored_first_actions: list[tuple[Action, float]] = []
    for first_action, first_score, next_state in first_candidates:
        if next_state.winner is not None:
            terminal_score = (
                SEARCH_WIN_SCORE - 1
                if next_state.winner == root_player
                else -SEARCH_WIN_SCORE + 1
            )
            scored_first_actions.append((first_action, terminal_score))
            continue

        total_score = first_score
        node_state = next_state
        for ply in range(1, plies):
            node_actions = legal_actions(node_state)
            if not node_actions:
                break
            actor = node_state.current_player
            response = _search_candidates(
                model,
                node_state,
                node_actions,
                device,
                1,
                score_all=False,
            )[0]
            _, response_score, next_state = response
            if next_state.winner is not None:
                plies_to_end = ply + 1
                terminal_score = (
                    SEARCH_WIN_SCORE - plies_to_end
                    if next_state.winner == root_player
                    else -SEARCH_WIN_SCORE + plies_to_end
                )
                total_score = terminal_score + 0.1 * total_score
                break
            root_score = response_score if actor == root_player else -response_score
            total_score += (SEARCH_DISCOUNT**ply) * root_score
            node_state = next_state
        scored_first_actions.append((first_action, total_score))

    best_score = max(score for _, score in scored_first_actions)
    best_actions = [
        action
        for action, score in scored_first_actions
        if abs(score - best_score) <= 1e-6
    ]
    selected = rng.choice(best_actions)
    scored_first_actions.sort(key=lambda item: item[1], reverse=True)
    return selected, best_score, root_ranked, scored_first_actions


def _checkpoint_data(model: QNetwork, episode: int, seed: int) -> dict[str, object]:
    return {
        "format_version": 2,
        "rules": "classic-9x9",
        "episode": episode,
        "seed": seed,
        "architecture": {
            "input_planes": model.stem.in_channels,
            "channels": model.stem.out_channels,
            "residual_blocks": len(model.blocks),
        },
        "state_dict": model.state_dict(),
    }


def _save_checkpoint(
    model: QNetwork, path: Path, episode: int, seed: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint_data(model, episode, seed), path)


def train(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    online = QNetwork().to(device)
    target = QNetwork().to(device)
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.AdamW(online.parameters(), lr=args.learning_rate)
    replay: list[Experience] = []
    total_steps = 0
    updates = 0
    recent_losses: deque[Tensor] = deque(maxlen=200)
    decay_steps = max(args.episodes * 100, args.batch_size * 20)
    report_every = max(1, args.episodes // 10)

    print(f"Training device: {describe_device(device)}")
    print(
        f"Self-play: {args.episodes} episodes, max {args.max_turns} actions/game, "
        f"checkpoint: {args.checkpoint}"
    )

    for episode in range(1, args.episodes + 1):
        state = GameState.initial()
        actions_taken = 0
        pawn_moves = 0
        walls_placed = 0
        actions = legal_actions(state)
        before_potential = _potential(state, state.current_player)
        while state.winner is None and actions_taken < args.max_turns:
            if not actions:
                break

            epsilon = args.epsilon_end + (args.epsilon_start - args.epsilon_end) * max(
                0.0, 1.0 - total_steps / decay_steps
            )
            player = state.current_player
            action = _select_action(online, state, actions, device, rng, epsilon)
            if action.kind == "move":
                pawn_moves += 1
            else:
                walls_placed += 1
            next_state = apply_action(state, action, validate=False)
            after_potential = _potential(next_state, player)
            actions_taken += 1
            done = (
                next_state.winner is not None
                or actions_taken >= args.max_turns
            )
            reward = (
                PATH_REWARD_WEIGHT * (after_potential - before_potential)
                - STEP_REWARD_PENALTY
            )
            if action.kind == "move":
                reward += STEP_REWARD_PENALTY
            if next_state.winner == player:
                reward += 1.0

            next_legal = [] if done else legal_actions(next_state)
            experience = Experience(
                state=encode_state(state),
                action=encode_action(action, player),
                reward=reward,
                next_state=encode_state(next_state),
                next_actions=tuple(legal_action_indices(next_state, next_legal)),
                done=done,
            )
            if len(replay) < args.replay_size:
                replay.append(experience)
            else:
                replay[total_steps % args.replay_size] = experience
            state = next_state
            actions = next_legal
            before_potential = -after_potential
            total_steps += 1

            if len(replay) >= args.batch_size and total_steps % args.train_every == 0:
                batch = rng.sample(replay, args.batch_size)
                loss = _train_batch(
                    online, target, optimizer, batch, device, args.gamma
                )
                recent_losses.append(loss)
                updates += 1
                if updates % args.target_sync == 0:
                    target.load_state_dict(online.state_dict())

        if episode % report_every == 0 or episode == args.episodes:
            result = (
                "draw"
                if state.winner is None
                else f"player {state.winner + 1} won"
            )
            mean_loss = (
                torch.stack(tuple(recent_losses)).mean().item()
                if recent_losses
                else 0.0
            )
            print(
                f"Episode {episode}/{args.episodes}: {result} in {actions_taken} "
                f"actions ({pawn_moves} pawn moves, {walls_placed} walls); "
                f"epsilon={epsilon:.3f}; loss={mean_loss:.4f}; replay={len(replay)}"
            )
            _save_checkpoint(online, args.checkpoint, episode, args.seed)

    print(f"Saved trained model to {args.checkpoint}")


def load_model(path: Path, device: torch.device) -> QNetwork:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    version = checkpoint.get("format_version")
    if version not in (1, 2) or checkpoint.get("rules") != "classic-9x9":
        raise ValueError(f"Unsupported checkpoint format: {path}")
    architecture = checkpoint.get("architecture")
    if version == 1:
        architecture = {"input_planes": INPUT_PLANES, "channels": 48, "residual_blocks": 3}
    if not isinstance(architecture, dict):
        raise ValueError(f"Checkpoint is missing architecture metadata: {path}")
    input_planes = architecture.get("input_planes")
    channels = architecture.get("channels")
    residual_blocks = architecture.get("residual_blocks")
    if input_planes != INPUT_PLANES:
        raise ValueError(
            f"Checkpoint input planes do not match this game encoder: {path}"
        )
    if (
        not isinstance(channels, int)
        or not isinstance(residual_blocks, int)
        or channels <= 0
        or residual_blocks <= 0
    ):
        raise ValueError(f"Checkpoint architecture is invalid: {path}")
    model = QNetwork(
        channels=channels,
        residual_blocks=residual_blocks,
    ).to(device)
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except RuntimeError as error:
        raise ValueError(f"Checkpoint weights do not match its architecture: {path}") from error
    model.eval()
    return model


def _heuristic_action(
    state: GameState, actions: list[Action], rng: random.Random
) -> Action:
    player = state.current_player
    own_before = shortest_distance(state, player)
    opponent_before = shortest_distance(state, 1 - player)
    scored: list[tuple[float, Action]] = []

    for action in actions:
        candidate = apply_action(state, action, validate=False)
        score = _path_action_score(
            state, candidate, action, player, own_before, opponent_before
        )
        scored.append((score, action))

    best = max(score for score, _ in scored)
    return rng.choice([action for score, action in scored if score == best])


def _play_benchmark_game(
    model: QNetwork,
    opponent: str,
    model_player: int,
    device: torch.device,
    rng: random.Random,
    max_turns: int,
) -> tuple[int | None, int]:
    state = GameState.initial()
    turns = 0
    while state.winner is None and turns < max_turns:
        actions = legal_actions(state)
        if not actions:
            break
        if state.current_player == model_player:
            action, _, _, _ = choose_action_with_lookahead(
                model, state, actions, device, rng
            )
        elif opponent == "random":
            action = rng.choice(actions)
        else:
            action = _heuristic_action(state, actions, rng)
        state = apply_action(state, action, validate=False)
        turns += 1
    return state.winner, turns


def benchmark(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    model = load_model(args.checkpoint, device)
    rng = random.Random(args.seed)
    wins = 0
    draws = 0
    total_turns = 0
    print(f"Benchmark device: {describe_device(device)}")

    for game in range(args.games):
        model_player = game % 2
        winner, turns = _play_benchmark_game(
            model, args.opponent, model_player, device, rng, args.max_turns
        )
        total_turns += turns
        if winner is None:
            draws += 1
        elif winner == model_player:
            wins += 1
        if (game + 1) % max(1, args.games // 10) == 0 or game + 1 == args.games:
            print(f"Completed {game + 1}/{args.games} games.")

    losses = args.games - wins - draws
    print(
        f"Results vs {args.opponent}: wins={wins}, losses={losses}, draws={draws}, "
        f"win_rate={wins / args.games:.1%}, avg_actions={total_turns / args.games:.1f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and benchmark a neural agent for two-player Classic Barricade."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train by GPU-capable self-play")
    train_parser.add_argument("--episodes", type=int, default=300)
    train_parser.add_argument("--max-turns", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--replay-size", type=int, default=50_000)
    train_parser.add_argument("--train-every", type=int, default=4)
    train_parser.add_argument("--target-sync", type=int, default=300)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--gamma", type=float, default=0.95)
    train_parser.add_argument("--epsilon-start", type=float, default=1.0)
    train_parser.add_argument("--epsilon-end", type=float, default=0.08)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)

    benchmark_parser = commands.add_parser(
        "benchmark", help="Measure the trained agent against a baseline"
    )
    benchmark_parser.add_argument("--checkpoint", type=Path, required=True)
    benchmark_parser.add_argument("--games", type=int, default=40)
    benchmark_parser.add_argument(
        "--opponent", choices=("random", "heuristic"), default="random"
    )
    benchmark_parser.add_argument("--max-turns", type=int, default=300)
    benchmark_parser.add_argument("--seed", type=int, default=17)
    benchmark_parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train":
        if args.episodes <= 0 or args.max_turns <= 0 or args.batch_size <= 0:
            parser.error("--episodes, --max-turns, and --batch-size must be positive")
        if (
            args.replay_size < args.batch_size
            or args.train_every <= 0
            or args.target_sync <= 0
        ):
            parser.error(
                "--replay-size must be >= --batch-size; --train-every and "
                "--target-sync must be positive"
            )
        if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
            parser.error("Epsilon values must satisfy 0 <= end <= start <= 1")
        if args.learning_rate <= 0 or not 0 <= args.gamma <= 1:
            parser.error("--learning-rate must be positive and --gamma must be in [0, 1]")
        train(args)
    else:
        if args.games <= 0 or args.max_turns <= 0:
            parser.error("--games and --max-turns must be positive")
        benchmark(args)


if __name__ == "__main__":
    main()
