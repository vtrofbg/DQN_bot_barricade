"""Small, self-contained engine for two-player Classic Barricade."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

BOARD_SIZE = 9
WALL_SIZE = 8
INITIAL_WALLS = 10
MOVE_ACTIONS = BOARD_SIZE * BOARD_SIZE
WALL_ACTIONS_PER_ORIENTATION = WALL_SIZE * WALL_SIZE
ACTION_COUNT = MOVE_ACTIONS + 2 * WALL_ACTIONS_PER_ORIENTATION

Coord = tuple[int, int]
Orientation = Literal["horizontal", "vertical"]


@dataclass(frozen=True, slots=True)
class Action:
    kind: Literal["move", "wall"]
    row: int
    col: int
    orientation: Orientation | None = None


@dataclass(frozen=True, slots=True)
class GameState:
    pawns: tuple[Coord, Coord] = ((8, 4), (0, 4))
    horizontal_walls: frozenset[Coord] = frozenset()
    vertical_walls: frozenset[Coord] = frozenset()
    walls_left: tuple[int, int] = (INITIAL_WALLS, INITIAL_WALLS)
    current_player: int = 0
    winner: int | None = None

    @classmethod
    def initial(cls) -> GameState:
        return cls()


def _inside(position: Coord) -> bool:
    row, col = position
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def _horizontal_segments(walls: frozenset[Coord]) -> set[Coord]:
    return {(row, col + offset) for row, col in walls for offset in (0, 1)}


def _vertical_segments(walls: frozenset[Coord]) -> set[Coord]:
    return {(row + offset, col) for row, col in walls for offset in (0, 1)}


def _edge(first: Coord, second: Coord) -> tuple[Coord, Coord]:
    return (first, second) if first < second else (second, first)


def _is_wall_between_segments(
    horizontal: set[Coord], vertical: set[Coord], first: Coord, second: Coord
) -> bool:
    row_a, col_a = first
    row_b, col_b = second
    if row_a == row_b:
        return (row_a, min(col_a, col_b)) in vertical
    return (min(row_a, row_b), col_a) in horizontal


def _blocked_edges(action: Action) -> set[tuple[Coord, Coord]]:
    row, col = action.row, action.col
    if action.orientation == "horizontal":
        return {
            _edge((row, col), (row + 1, col)),
            _edge((row, col + 1), (row + 1, col + 1)),
        }
    return {
        _edge((row, col), (row, col + 1)),
        _edge((row + 1, col), (row + 1, col + 1)),
    }


def is_wall_between(state: GameState, first: Coord, second: Coord) -> bool:
    return _is_wall_between_segments(
        _horizontal_segments(state.horizontal_walls),
        _vertical_segments(state.vertical_walls),
        first,
        second,
    )


def _moves_from(state: GameState, player: int, origin: Coord) -> list[Coord]:
    opponent = state.pawns[1 - player]
    horizontal = _horizontal_segments(state.horizontal_walls)
    vertical = _vertical_segments(state.vertical_walls)
    moves: set[Coord] = set()
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))

    for row_delta, col_delta in directions:
        adjacent = origin[0] + row_delta, origin[1] + col_delta
        if not _inside(adjacent) or _is_wall_between_segments(
            horizontal, vertical, origin, adjacent
        ):
            continue
        if adjacent != opponent:
            moves.add(adjacent)
            continue

        behind = adjacent[0] + row_delta, adjacent[1] + col_delta
        if (
            _inside(behind)
            and behind != state.pawns[player]
            and not _is_wall_between_segments(horizontal, vertical, adjacent, behind)
        ):
            moves.add(behind)
            continue

        side_directions = (
            ((0, -1), (0, 1))
            if row_delta
            else ((-1, 0), (1, 0))
        )
        for side_row, side_col in side_directions:
            diagonal = adjacent[0] + side_row, adjacent[1] + side_col
            if (
                _inside(diagonal)
                and diagonal != state.pawns[player]
                and not _is_wall_between_segments(horizontal, vertical, adjacent, diagonal)
            ):
                moves.add(diagonal)

    return sorted(moves)


def legal_moves(state: GameState, player: int | None = None) -> list[Action]:
    player = state.current_player if player is None else player
    return [
        Action("move", row, col)
        for row, col in _moves_from(state, player, state.pawns[player])
    ]


def _shortest_route(state: GameState, player: int) -> list[Coord] | None:
    start = state.pawns[player]
    goal_row = 0 if player == 0 else BOARD_SIZE - 1
    horizontal = _horizontal_segments(state.horizontal_walls)
    vertical = _vertical_segments(state.vertical_walls)
    queue = deque([start])
    parents: dict[Coord, Coord | None] = {start: None}

    while queue:
        position = queue.popleft()
        if position[0] == goal_row:
            route = [position]
            while parents[route[-1]] is not None:
                route.append(parents[route[-1]])  # type: ignore[arg-type]
            return list(reversed(route))
        for row_delta, col_delta in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = position[0] + row_delta, position[1] + col_delta
            if (
                _inside(neighbor)
                and neighbor not in parents
                and not _is_wall_between_segments(horizontal, vertical, position, neighbor)
            ):
                parents[neighbor] = position
                queue.append(neighbor)
    return None


def shortest_distance(state: GameState, player: int) -> int:
    route = _shortest_route(state, player)
    return len(route) - 1 if route else BOARD_SIZE * BOARD_SIZE


def _crossing_is_allowed(
    segments: set[Coord], row: int, col: int, horizontal_wall: bool
) -> bool:
    if horizontal_wall:
        if (row, col) not in segments or (row + 1, col) not in segments:
            return True
        start = row
        while start > 0 and (start - 1, col) in segments:
            start -= 1
        end = row + 1
        while end + 1 < BOARD_SIZE and (end + 1, col) in segments:
            end += 1
        offset = row - start
    else:
        if (row, col) not in segments or (row, col + 1) not in segments:
            return True
        start = col
        while start > 0 and (row, start - 1) in segments:
            start -= 1
        end = col + 1
        while end + 1 < BOARD_SIZE and (row, end + 1) in segments:
            end += 1
        offset = col - start

    length = end - start + 1
    return length >= 4 and length % 2 == 0 and offset % 2 == 1


def _wall_geometry_is_clear(
    state: GameState,
    action: Action,
    horizontal: set[Coord] | None = None,
    vertical: set[Coord] | None = None,
) -> bool:
    row, col = action.row, action.col
    if not (0 <= row < WALL_SIZE and 0 <= col < WALL_SIZE):
        return False

    if horizontal is None:
        horizontal = _horizontal_segments(state.horizontal_walls)
    if vertical is None:
        vertical = _vertical_segments(state.vertical_walls)
    if action.orientation == "horizontal":
        if (row, col) in horizontal or (row, col + 1) in horizontal:
            return False
        return _crossing_is_allowed(vertical, row, col, True)
    if action.orientation == "vertical":
        if (row, col) in vertical or (row + 1, col) in vertical:
            return False
        return _crossing_is_allowed(horizontal, row, col, False)
    return False


def _with_wall(state: GameState, action: Action) -> GameState:
    if action.orientation == "horizontal":
        return GameState(
            pawns=state.pawns,
            horizontal_walls=state.horizontal_walls | {(action.row, action.col)},
            vertical_walls=state.vertical_walls,
            walls_left=state.walls_left,
            current_player=state.current_player,
            winner=state.winner,
        )
    return GameState(
        pawns=state.pawns,
        horizontal_walls=state.horizontal_walls,
        vertical_walls=state.vertical_walls | {(action.row, action.col)},
        walls_left=state.walls_left,
        current_player=state.current_player,
        winner=state.winner,
    )


def _route_edges(route: list[Coord]) -> set[tuple[Coord, Coord]]:
    return {_edge(first, second) for first, second in zip(route, route[1:])}


def _legal_wall_actions(state: GameState) -> list[Action]:
    if state.walls_left[state.current_player] <= 0:
        return []

    routes = [_shortest_route(state, player) for player in (0, 1)]
    if any(route is None for route in routes):
        return []
    horizontal = _horizontal_segments(state.horizontal_walls)
    vertical = _vertical_segments(state.vertical_walls)
    route_edges = [_route_edges(route) for route in routes if route is not None]
    actions: list[Action] = []

    for orientation in ("horizontal", "vertical"):
        for row in range(WALL_SIZE):
            for col in range(WALL_SIZE):
                action = Action("wall", row, col, orientation)
                if not _wall_geometry_is_clear(state, action, horizontal, vertical):
                    continue
                blocked = _blocked_edges(action)
                candidate = _with_wall(state, action)
                if any(
                    blocked & route_edges[player]
                    and _shortest_route(candidate, player) is None
                    for player in (0, 1)
                ):
                    continue
                actions.append(action)
    return actions


def legal_actions(state: GameState) -> list[Action]:
    if state.winner is not None:
        return []
    return legal_moves(state) + _legal_wall_actions(state)


def apply_action(
    state: GameState, action: Action, *, validate: bool = True
) -> GameState:
    if state.winner is not None:
        raise ValueError("The game is already over.")
    player = state.current_player
    if validate and action not in legal_actions(state):
        raise ValueError(f"Illegal action: {action}")

    pawns = state.pawns
    horizontal_walls = state.horizontal_walls
    vertical_walls = state.vertical_walls
    walls_left = state.walls_left
    winner = None

    if action.kind == "move":
        if not _inside((action.row, action.col)):
            raise ValueError(f"Move is outside the board: {action}")
        mutable_pawns = list(pawns)
        mutable_pawns[player] = action.row, action.col
        pawns = tuple(mutable_pawns)
        if action.row == (0 if player == 0 else BOARD_SIZE - 1):
            winner = player
    elif action.kind == "wall" and action.orientation in ("horizontal", "vertical"):
        if not (0 <= action.row < WALL_SIZE and 0 <= action.col < WALL_SIZE):
            raise ValueError(f"Wall is outside the board: {action}")
        remaining = list(walls_left)
        remaining[player] -= 1
        walls_left = tuple(remaining)
        if action.orientation == "horizontal":
            horizontal_walls = horizontal_walls | {(action.row, action.col)}
        else:
            vertical_walls = vertical_walls | {(action.row, action.col)}
    else:
        raise ValueError(f"Unknown action: {action}")

    return GameState(
        pawns=pawns,
        horizontal_walls=horizontal_walls,
        vertical_walls=vertical_walls,
        walls_left=walls_left,
        current_player=1 - player,
        winner=winner,
    )


def encode_state(state: GameState) -> bytes:
    """Encode the board from the current player's perspective for the network."""
    rotate = state.current_player == 1
    planes = [bytearray(BOARD_SIZE * BOARD_SIZE) for _ in range(8)]

    def cell(position: Coord) -> Coord:
        row, col = position
        return (BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col) if rotate else position

    for player, position in enumerate(state.pawns):
        row, col = cell(position)
        plane = 0 if player == state.current_player else 1
        planes[plane][row * BOARD_SIZE + col] = 255

    for row, col in state.horizontal_walls:
        if rotate:
            row, col = WALL_SIZE - 1 - row, WALL_SIZE - 1 - col
        for wall_col in (col, col + 1):
            planes[2][(row + 1) * BOARD_SIZE + wall_col] = 255

    for row, col in state.vertical_walls:
        if rotate:
            row, col = WALL_SIZE - 1 - row, WALL_SIZE - 1 - col
        for wall_row in (row, row + 1):
            planes[3][wall_row * BOARD_SIZE + col + 1] = 255

    current_walls = state.walls_left[state.current_player]
    opponent_walls = state.walls_left[1 - state.current_player]
    planes[4][:] = bytes([round(255 * current_walls / INITIAL_WALLS)]) * 81
    planes[5][:] = bytes([round(255 * opponent_walls / INITIAL_WALLS)]) * 81
    planes[6][:BOARD_SIZE] = bytes([255]) * BOARD_SIZE
    planes[7][-BOARD_SIZE:] = bytes([255]) * BOARD_SIZE
    return b"".join(planes)


def encode_action(action: Action, player: int) -> int:
    row, col = action.row, action.col
    if player == 1:
        if action.kind == "move":
            row, col = BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col
        else:
            row, col = WALL_SIZE - 1 - row, WALL_SIZE - 1 - col

    if action.kind == "move":
        return row * BOARD_SIZE + col
    if action.orientation == "horizontal":
        return MOVE_ACTIONS + row * WALL_SIZE + col
    if action.orientation == "vertical":
        return MOVE_ACTIONS + WALL_ACTIONS_PER_ORIENTATION + row * WALL_SIZE + col
    raise ValueError(f"Unknown action: {action}")


def decode_action(index: int, player: int) -> Action:
    if not 0 <= index < ACTION_COUNT:
        raise ValueError(f"Action index is outside the action space: {index}")
    if index < MOVE_ACTIONS:
        row, col = divmod(index, BOARD_SIZE)
        if player == 1:
            row, col = BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col
        return Action("move", row, col)

    index -= MOVE_ACTIONS
    orientation: Orientation
    if index < WALL_ACTIONS_PER_ORIENTATION:
        orientation = "horizontal"
    else:
        orientation = "vertical"
        index -= WALL_ACTIONS_PER_ORIENTATION
    row, col = divmod(index, WALL_SIZE)
    if player == 1:
        row, col = WALL_SIZE - 1 - row, WALL_SIZE - 1 - col
    return Action("wall", row, col, orientation)


def legal_action_indices(state: GameState, actions: list[Action] | None = None) -> list[int]:
    if actions is None:
        actions = legal_actions(state)
    return [encode_action(action, state.current_player) for action in actions]
