"""Playwright bot for Barricade's computer and local games."""

import argparse
import getpass
import logging
import os
import random
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from barricade_game import (
    Action,
    GameState,
    apply_action,
    legal_actions,
    legal_moves,
    shortest_distance,
)


DEFAULT_URL = "https://barricade.gg/computer"
LOGIN_URL = "https://barricade.gg/login?source=nav"
BOARD_SELECTOR = "[data-board-root]"
LEGAL_MOVE_SELECTOR = f'{BOARD_SELECTOR} [data-tutorial="legal-move"]'
MAX_WALL_ATTEMPTS = 8
WALL_ACTION_TIMEOUT_MS = 5_000
MIN_MOVE_DELAY_SECONDS = 2.0
MAX_MOVE_DELAY_SECONDS = 6.0
LOGIN_TIMEOUT_MS = 30_000
MAX_STALE_DECISION_RETRIES = 3
SELECTED_DIFFICULTY_STORAGE_KEY = "barricadeBot.selectedDifficulty"
COMPUTER_DIFFICULTIES = ("easy", "medium", "hard", "advanced", "expert")
LOGGER = logging.getLogger(__name__)


def _configure_logging(log_directory: Path | None = None) -> Path:
    directory = (
        log_directory
        if log_directory is not None
        else Path(__file__).resolve().parent / "log"
    )
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"game-{datetime.now():%Y%m%d-%H%M%S-%f}.log"

    for handler in LOGGER.handlers[:]:
        LOGGER.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("%(asctime)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)
    LOGGER.propagate = False
    return log_path


def _next_move_delay(rng: random.Random, fixed_delay: float | None) -> float:
    if fixed_delay is not None:
        return fixed_delay
    return rng.uniform(MIN_MOVE_DELAY_SECONDS, MAX_MOVE_DELAY_SECONDS)


def _load_login_environment(env_path: Path | None = None) -> None:
    path = env_path or Path(__file__).resolve().parent / ".env"
    if not path.is_file():
        return

    allowed_keys = {"BARRICADE_USERNAME", "BARRICADE_PASSWORD"}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        key, separator, value = entry.partition("=")
        key = key.strip()
        if not separator:
            raise ValueError(f"Invalid .env entry on line {line_number}; expected KEY=VALUE.")
        if key not in allowed_keys or key in os.environ:
            continue

        value = value.strip()
        if value.startswith(("'", '"')):
            quote = value[0]
            if len(value) < 2 or not value.endswith(quote):
                raise ValueError(f"Unclosed quote in .env entry on line {line_number}.")
            value = value[1:-1]
        elif value.endswith(("'", '"')):
            raise ValueError(f"Unmatched quote in .env entry on line {line_number}.")
        os.environ[key] = value


def _login_credentials() -> tuple[str, str]:
    _load_login_environment()
    username = os.environ.get("BARRICADE_USERNAME") or input(
        "Barricade username or email: "
    )
    password = os.environ.get("BARRICADE_PASSWORD") or getpass.getpass(
        "Barricade password: "
    )
    if not username.strip() or not password:
        raise RuntimeError("Barricade username and password are required.")
    return username.strip(), password


def _automatic_sign_in(page, timeout_error) -> None:
    username, password = _login_credentials()
    page.goto(LOGIN_URL, wait_until="domcontentloaded")
    username_field = page.locator("#login-identifier")
    password_field = page.locator("#login-password")
    username_field.wait_for(state="visible", timeout=LOGIN_TIMEOUT_MS)
    password_field.wait_for(state="visible", timeout=LOGIN_TIMEOUT_MS)
    username_field.fill(username)
    password_field.fill(password)
    page.get_by_role("button", name="Log in", exact=True).click()
    try:
        page.wait_for_function(
            "() => window.location.pathname !== '/login'",
            timeout=LOGIN_TIMEOUT_MS,
        )
    except timeout_error as error:
        alert = " ".join(page.locator('[role="alert"]').all_inner_texts()).strip()
        detail = f" Site message: {alert}" if alert else ""
        raise RuntimeError(
            "Barricade sign-in did not complete. Check the credentials and try again."
            f"{detail}"
        ) from error
    LOGGER.info("Signed in to Barricade.")


def _pause_after_action(
    page,
    rng: random.Random,
    fixed_delay: float | None,
    walls_left: int,
) -> None:
    delay = _next_move_delay(rng, fixed_delay)
    if walls_left == 0:
        delay *= 0.5
    LOGGER.info("Waiting %.2f seconds before the next move.", delay)
    page.wait_for_timeout(int(delay * 1000))


def validate_game_url(url: str) -> None:
    parsed = urlsplit(url)
    allowed_paths = ("/computer", "/local")
    allowed_path = any(
        parsed.path == path or parsed.path.startswith(f"{path}/")
        for path in allowed_paths
    )
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "barricade.gg"
        or not allowed_path
    ):
        raise ValueError(
            "For fair play, this bot only supports Barricade computer or local-game URLs."
        )


def visible_legal_moves(page):
    moves = page.locator(LEGAL_MOVE_SELECTOR)
    return [
        moves.nth(index)
        for index in range(moves.count())
        if moves.nth(index).is_visible()
    ]


def _position_from_transform(
    transform: str, step_x: float, step_y: float
) -> tuple[int, int]:
    match = re.fullmatch(
        r"translate\(\s*(-?\d+(?:\.\d+)?)%,\s*(-?\d+(?:\.\d+)?)%\s*\)",
        transform,
    )
    if match is None:
        raise RuntimeError(f"Unrecognized pawn position transform: {transform!r}")

    x_percent, y_percent = (float(value) for value in match.groups())
    if step_x <= 0 or step_y <= 0:
        raise RuntimeError("Could not determine the board's square spacing.")
    col = round(x_percent / step_x)
    row = round(y_percent / step_y)
    if (
        not 0 <= row < 9
        or not 0 <= col < 9
        or abs(y_percent - row * step_y) > 1
        or abs(x_percent - col * step_x) > 1
    ):
        raise RuntimeError(f"Pawn transform is outside the board: {transform!r}")
    return row, col


def _state_from_snapshot(snapshot, current_player: int | None) -> GameState:
    step_x, step_y = snapshot["position_step"]
    if not isinstance(step_x, (int, float)) or not isinstance(step_y, (int, float)):
        raise RuntimeError("Could not determine the board's square spacing.")
    pawns: dict[int, tuple[int, int]] = {}
    for item in snapshot["pawns"]:
        player = int(item["id"]) - 1
        if player not in (0, 1) or player in pawns:
            raise RuntimeError("Could not identify both player pawns on the board.")
        pawns[player] = _position_from_transform(item["transform"], step_x, step_y)
    if set(pawns) != {0, 1}:
        raise RuntimeError("Could not identify both player pawns on the board.")
    if current_player is None:
        current_player = snapshot.get("bottom_player")
        if current_player not in (0, 1):
            raise RuntimeError("Could not identify the pawn at the bottom of the board.")

    wall_counts: dict[int, int] = {}
    for item in snapshot["wall_counts"]:
        player = item["player"]
        label = item["label"]
        if not isinstance(label, str):
            raise RuntimeError("Could not read both players' remaining barricade counts.")
        match = re.fullmatch(
            r"\s*(\d+)\s*/\s*10 barricades\s*", label, re.I
        )
        if player not in (0, 1) or player in wall_counts or match is None:
            raise RuntimeError("Could not read both players' remaining barricade counts.")
        wall_counts[player] = int(match.group(1))
    if set(wall_counts) != {0, 1} or any(
        not 0 <= count <= 10 for count in wall_counts.values()
    ):
        raise RuntimeError("Could not read both players' remaining barricade counts.")

    horizontal_walls: set[tuple[int, int]] = set()
    vertical_walls: set[tuple[int, int]] = set()
    for slot in snapshot["walls"]:
        match = re.fullmatch(r"slot-(horizontal|vertical)-(\d+)-(\d+)", slot)
        if match is None:
            raise RuntimeError(f"Unrecognized barricade location on the board: {slot!r}")
        orientation, row_text, col_text = match.groups()
        row, col = int(row_text), int(col_text)
        if not 0 <= row < 8 or not 0 <= col < 8:
            raise RuntimeError(f"Barricade location is outside the board: {slot!r}")
        (horizontal_walls if orientation == "horizontal" else vertical_walls).add(
            (row, col)
        )

    winner = None
    if pawns[0][0] == 0:
        winner = 0
    elif pawns[1][0] == 8:
        winner = 1

    return GameState(
        pawns=(pawns[0], pawns[1]),
        horizontal_walls=frozenset(horizontal_walls),
        vertical_walls=frozenset(vertical_walls),
        walls_left=(wall_counts[0], wall_counts[1]),
        current_player=current_player,
        winner=winner,
    )


def _is_initial_board(state: GameState) -> bool:
    return (
        state.pawns == ((8, 4), (0, 4))
        and not state.horizontal_walls
        and not state.vertical_walls
        and state.walls_left == (10, 10)
        and state.winner is None
    )


def _start_browser_game(page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded")
    page.locator(BOARD_SELECTOR).first.wait_for(state="visible", timeout=0)
    skip = page.get_by_role("button", name="Skip", exact=True)
    if skip.count() and skip.first.is_visible():
        skip.first.click()


def _wait_for_manual_browser_game(page) -> str | None:
    capture_script = f"""(() => {{
        const storageKey = "{SELECTED_DIFFICULTY_STORAGE_KEY}";
        const difficulties = new Set(
            ["easy", "medium", "hard", "advanced", "expert"]
        );
        document.addEventListener("click", event => {{
            const button = event.target instanceof Element
                ? event.target.closest("button")
                : null;
            if (!button) return;
            const label = button.textContent.trim().toLowerCase();
            if (difficulties.has(label)) {{
                sessionStorage.setItem(storageKey, label);
            }} else if (label === "start game") {{
                const selected = Array.from(
                    document.querySelectorAll('button[aria-pressed="true"]')
                )
                    .map(item => item.textContent.trim().toLowerCase())
                    .find(value => difficulties.has(value));
                if (selected) sessionStorage.setItem(storageKey, selected);
            }}
        }}, true);
    }})();"""
    page.evaluate(
        f"() => sessionStorage.removeItem('{SELECTED_DIFFICULTY_STORAGE_KEY}')"
    )
    page.add_init_script(capture_script)
    page.evaluate(capture_script)
    LOGGER.info(
        "Sign-in complete. Open and start a computer game in this browser tab."
    )
    page.locator(BOARD_SELECTOR).first.wait_for(state="visible", timeout=0)

    difficulty = page.evaluate(
        f"() => sessionStorage.getItem('{SELECTED_DIFFICULTY_STORAGE_KEY}')"
    )
    if difficulty not in COMPUTER_DIFFICULTIES:
        LOGGER.warning("Could not capture the selected computer difficulty.")
        difficulty = None
    else:
        LOGGER.info("Selected computer difficulty in browser: %s.", difficulty)

    skip = page.get_by_role("button", name="Skip", exact=True)
    if skip.count() and skip.first.is_visible():
        skip.first.click()
    return difficulty


def read_game_state(page, current_player: int | None) -> GameState:
    snapshot = page.evaluate(
        """() => {
            const board = document.querySelector('[data-board-root]');
            if (!board) return null;
            const style = getComputedStyle(board);
            const columns = style.gridTemplateColumns.split(/\\s+/).map(parseFloat);
            const rows = style.gridTemplateRows.split(/\\s+/).map(parseFloat);
            const positionStep = tracks => {
                if (tracks.length < 3 || !Number.isFinite(tracks[1])
                    || !Number.isFinite(tracks[2]) || tracks[1] <= 0
                    || tracks[2] < 0) return null;
                return 100 * (tracks[1] + tracks[2]) / tracks[1];
            };
            const playerByColor = Object.fromEntries(
                Array.from(board.querySelectorAll('[data-pawn]'))
                    .map(pawn => {
                        const color = ['red', 'blue'].find(candidate =>
                            pawn.classList.contains(`bg-${candidate}-500`));
                        return [color, Number(pawn.getAttribute('data-pawn')) - 1];
                    })
                    .filter(([color]) => color)
            );
            const playerCards = Array.from(
                document.querySelectorAll('[data-tutorial="player-cards"]')
            );
            const colorForCard = card => {
                const marker = card.querySelector(
                    '[class*="bg-red-500"], [class*="bg-blue-500"]'
                );
                return marker && ['red', 'blue'].find(candidate =>
                    marker.classList.contains(`bg-${candidate}-500`));
            };
            const playerForCard = card => {
                const color = colorForCard(card);
                return color ? playerByColor[color] : null;
            };
            const wallCounts = playerCards
                .map(card => {
                    const player = playerForCard(card);
                    const label = Array.from(card.querySelectorAll('[title]'))
                        .map(element => element.getAttribute('title'))
                        .find(value => /^\\d+\\/\\s*10 barricades$/i.test(value || ''));
                    return player === 0 || player === 1 ? { player, label } : null;
                })
                .filter(Boolean);
            const pawnPositions = Array.from(
                board.querySelectorAll('[data-pawn]')
            ).map(pawn => {
                const bounds = pawn.getBoundingClientRect();
                return {
                    id: pawn.getAttribute('data-pawn'),
                    transform: pawn.parentElement.style.transform,
                    screen_y: bounds.top + bounds.height / 2,
                };
            });
            const bottomPawn = pawnPositions.reduce(
                (bottom, pawn) => pawn.screen_y > bottom.screen_y ? pawn : bottom
            );
            return {
                pawns: pawnPositions.map(({ id, transform }) => ({ id, transform })),
                walls: Array.from(board.querySelectorAll('[data-testid^="wall-bar-"]'))
                    .map(bar => bar.closest('[data-slot]')?.getAttribute('data-slot'))
                    .filter(Boolean),
                wall_counts: wallCounts,
                bottom_player: Number(bottomPawn.id) - 1,
                position_step: [positionStep(columns), positionStep(rows)],
            };
        }"""
    )
    if snapshot is None:
        raise RuntimeError("Could not find the Barricade board in the browser.")
    return _state_from_snapshot(snapshot, current_player)


def _move_grid_area(move) -> tuple[int, int]:
    values = re.findall(r"\d+", move.evaluate("(element) => element.style.gridArea"))
    if len(values) < 2:
        raise RuntimeError("Could not read the destination of a legal browser move.")
    return int(values[0]), int(values[1])


def click_model_move(moves, action: Action) -> bool:
    expected_area = (2 * action.row + 2, 2 * action.col + 2)
    legal_areas = []
    for move in moves:
        legal_area = _move_grid_area(move)
        legal_areas.append(legal_area)
        if legal_area == expected_area:
            move.click()
            return True
    LOGGER.warning(
        "Discarding stale model move (%s, %s): expected browser cell %s; "
        "current legal cells are %s.",
        action.row,
        action.col,
        expected_area,
        legal_areas,
    )
    return False


def _browser_move_turn(moves, state: GameState, model_player: int) -> str:
    browser_areas = {_move_grid_area(move) for move in moves}
    player_areas = {
        (2 * action.row + 2, 2 * action.col + 2)
        for action in legal_moves(state, model_player)
    }
    if browser_areas == player_areas:
        return "model"

    opponent_areas = {
        (2 * action.row + 2, 2 * action.col + 2)
        for action in legal_moves(state, 1 - model_player)
    }
    if browser_areas == opponent_areas:
        return "opponent"
    return "unknown"


def describe_action(action: Action) -> str:
    if action.kind == "move":
        return f"move({action.row}, {action.col})"
    return f"{action.orientation} wall({action.row}, {action.col})"


def place_model_wall(page, action: Action, timeout_error) -> None:
    orientation = action.orientation
    if orientation not in ("horizontal", "vertical"):
        raise RuntimeError(f"Invalid model barricade orientation: {orientation!r}")
    slot_id = f"slot-{orientation}-{action.row}-{action.col}"
    rack = page.locator(f'[data-rack-wall="{orientation}"]').first
    target = page.locator(BOARD_SELECTOR).locator(f'[data-slot="{slot_id}"]')
    if not target.count():
        raise RuntimeError(f"The browser does not show model-selected slot {slot_id}.")

    LOGGER.info("Placing model-selected barricade at %s.", slot_id)
    try:
        if rack.count() and rack.is_visible():
            source = rack.locator("xpath=..")
            if source.get_attribute("aria-disabled") != "true":
                source.click(timeout=WALL_ACTION_TIMEOUT_MS)
        target.wait_for(state="visible", timeout=WALL_ACTION_TIMEOUT_MS)
        box = target.bounding_box()
        if box is None:
            raise RuntimeError(
                f"Could not determine the size of model-selected slot {slot_id}."
            )
        position = (
            {"x": box["width"] * 0.25, "y": box["height"] / 2}
            if orientation == "horizontal"
            else {"x": box["width"] / 2, "y": box["height"] * 0.25}
        )
        target.click(position=position, timeout=WALL_ACTION_TIMEOUT_MS)
        target.locator('[data-testid^="wall-bar-"]').wait_for(
            state="attached", timeout=WALL_ACTION_TIMEOUT_MS
        )
    except timeout_error as error:
        LOGGER.exception("Wall placement failed for %s.", slot_id)
        raise RuntimeError(
            f"The browser did not accept the model-selected barricade at {slot_id}."
        ) from error


def place_random_wall(page, rng: random.Random, timeout_error) -> tuple[bool, bool]:
    """Return (attempted, placed) while trying a few random open wall slots."""
    orientations = ["horizontal", "vertical"]
    rng.shuffle(orientations)

    for orientation in orientations:
        wall = page.locator(f'[data-rack-wall="{orientation}"]').first
        if not wall.count() or not wall.is_visible():
            continue

        source = wall.locator("xpath=..")
        if source.get_attribute("aria-disabled") == "true":
            continue

        prefix = f"slot-{orientation}-"
        slots = page.locator(BOARD_SELECTOR).locator("[data-slot]").evaluate_all(
            """elements => elements
                .filter(element => {
                    const style = getComputedStyle(element);
                    return element.id.startsWith("slot-")
                        && style.pointerEvents !== "none"
                        && Number(style.opacity) > 0.5
                        && !element.querySelector('[data-testid^="wall-bar-"]');
                })
                .map(element => element.id)"""
        )
        slots = [slot for slot in slots if slot.startswith(prefix)]
        rng.shuffle(slots)
        if not slots:
            continue

        bars = page.locator(f'{BOARD_SELECTOR} [data-testid^="wall-bar-"]')
        for slot_id in slots[:MAX_WALL_ATTEMPTS]:
            before = bars.count()
            target = page.locator(f'[data-slot="{slot_id}"]')
            try:
                source.drag_to(target, timeout=1500)
                page.wait_for_function(
                    "(before) => document.querySelectorAll("
                    "'[data-board-root] [data-testid^=\"wall-bar-\"]').length > before",
                    arg=before,
                    timeout=900,
                )
                return True, True
            except timeout_error:
                continue
        return True, False

    return False, False


def run(
    url: str,
    delay: float | None,
    checkpoint: Path | None = None,
    device_name: str = "auto",
) -> None:
    validate_game_url(url)
    log_path = _configure_logging()
    LOGGER.info("Logging to %s", log_path)
    is_local_game = urlsplit(url).path.startswith("/local")

    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as error:
        if error.name != "playwright":
            raise
        raise SystemExit(
            "Playwright is not installed. Run `python -m pip install -r requirements.txt` "
            "and `python -m playwright install chromium`."
        ) from error

    model = None
    model_device = None
    if checkpoint is not None:
        from ml_cli import choose_device, load_model

        model_device = choose_device(device_name)
        model = load_model(checkpoint, model_device)
        LOGGER.info("Loaded model %s on %s.", checkpoint, model_device)

    rng = random.Random()
    local_player = 0
    decision_number = 0
    game_number = 0
    game_has_progress = False
    game_result_logged = False
    awaiting_next_game = False
    model_player = None
    stale_decision_retries = 0

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=False)
        try:
            page = browser.new_page()
            if not is_local_game:
                _automatic_sign_in(page, PlaywrightTimeoutError)
            if is_local_game:
                _start_browser_game(page, url)
            else:
                _wait_for_manual_browser_game(page)

            LOGGER.info("Watching %s. Press Ctrl+C to stop.", page.url)

            while not page.is_closed():
                moves = visible_legal_moves(page)
                current_player = local_player if is_local_game else model_player
                state = read_game_state(page, current_player)
                current_player = state.current_player
                is_initial_board = _is_initial_board(state)
                if game_number == 0:
                    game_number = 1
                    LOGGER.info("Game %s started.", game_number)
                    if not is_local_game:
                        model_player = current_player
                        LOGGER.info(
                            "Model controls the bottom-side player %s.",
                            current_player + 1,
                        )
                elif awaiting_next_game:
                    if not is_initial_board:
                        page.wait_for_timeout(500)
                        continue
                    LOGGER.info("New game board detected in the browser.")
                    awaiting_next_game = False
                    game_number += 1
                    game_has_progress = False
                    game_result_logged = False
                    decision_number = 0
                    local_player = 0
                    stale_decision_retries = 0
                    if not is_local_game:
                        model_player = read_game_state(page, None).current_player
                        LOGGER.info(
                            "Model controls the bottom-side player %s.",
                            model_player + 1,
                        )
                    LOGGER.info("Game %s started.", game_number)
                    continue
                elif is_initial_board and game_has_progress:
                    if not game_result_logged:
                        LOGGER.info(
                            f"Game {game_number} result: unavailable "
                            "(board reset before the terminal position was observed)."
                        )
                    awaiting_next_game = True
                    page.wait_for_timeout(500)
                    continue
                elif not is_initial_board:
                    game_has_progress = True

                if state.winner is not None:
                    if not game_result_logged:
                        if is_local_game:
                            result = f"player {state.winner + 1} won"
                        else:
                            result = (
                                "model won"
                                if state.winner == current_player
                                else "computer won"
                            )
                        LOGGER.info("Game %s result: %s.", game_number, result)
                        game_result_logged = True
                    awaiting_next_game = True
                    page.wait_for_timeout(500)
                    continue

                if moves and not is_local_game:
                    browser_turn = _browser_move_turn(
                        moves, state, current_player
                    )
                    if browser_turn == "opponent":
                        stale_decision_retries = 0
                        page.wait_for_timeout(250)
                        continue
                    if browser_turn == "unknown":
                        stale_decision_retries += 1
                        if stale_decision_retries >= MAX_STALE_DECISION_RETRIES:
                            LOGGER.warning(
                                "Browser legal moves do not match either player "
                                "state; waiting for the board to synchronize."
                            )
                            stale_decision_retries = 0
                        page.wait_for_timeout(250)
                        continue

                if moves:
                    if model is not None:
                        from ml_cli import choose_action_with_lookahead

                        actions = legal_actions(state)
                        if not actions:
                            raise RuntimeError(
                                "The browser shows a turn, but the model found no legal actions."
                            )
                        (
                            action,
                            search_score,
                            ranked_actions,
                            searched_actions,
                        ) = (
                            choose_action_with_lookahead(
                                model, state, actions, model_device, rng
                            )
                        )
                        latest_state = read_game_state(page, current_player)
                        if latest_state != state:
                            stale_decision_retries += 1
                            LOGGER.warning(
                                "Board changed during search; discarding the "
                                "decision and refreshing state (%s/%s).",
                                stale_decision_retries,
                                MAX_STALE_DECISION_RETRIES,
                            )
                            if stale_decision_retries >= MAX_STALE_DECISION_RETRIES:
                                LOGGER.warning(
                                    "Repeated state changes during search; "
                                    "continuing to wait for a stable turn."
                                )
                                stale_decision_retries = 0
                            page.wait_for_timeout(250)
                            continue

                        latest_moves = visible_legal_moves(page)
                        if not latest_moves:
                            page.wait_for_timeout(250)
                            continue
                        latest_turn = (
                            "model"
                            if is_local_game
                            else _browser_move_turn(
                                latest_moves, latest_state, current_player
                            )
                        )
                        if latest_turn != "model":
                            page.wait_for_timeout(250)
                            continue

                        action_score = next(
                            score
                            for candidate, score in ranked_actions
                            if candidate == action
                        )
                        opponent = 1 - current_player
                        own_distance_before = shortest_distance(state, current_player)
                        opponent_distance_before = shortest_distance(state, opponent)
                        next_state = apply_action(state, action, validate=False)
                        own_distance_after = shortest_distance(
                            next_state, current_player
                        )
                        opponent_distance_after = shortest_distance(
                            next_state, opponent
                        )
                        LOGGER.info(
                            "Executing model action for player %s: %s.",
                            current_player + 1,
                            describe_action(action),
                        )
                        if action.kind == "move":
                            if not click_model_move(latest_moves, action):
                                stale_decision_retries += 1
                                if (
                                    stale_decision_retries
                                    >= MAX_STALE_DECISION_RETRIES
                                ):
                                    LOGGER.warning(
                                        "Repeated browser/model move mismatches; "
                                        "waiting for matching legal moves."
                                    )
                                    stale_decision_retries = 0
                                page.wait_for_timeout(250)
                                continue
                        else:
                            place_model_wall(
                                page, action, PlaywrightTimeoutError
                            )
                        stale_decision_retries = 0
                        decision_number += 1
                        q_scores = dict(ranked_actions)
                        searched_summary = "; ".join(
                            f"{describe_action(candidate)} "
                            f"search={candidate_score:.3f}, "
                            f"Q={q_scores[candidate]:.3f}"
                            for candidate, candidate_score in searched_actions
                        )
                        LOGGER.info(
                            f"Model step {decision_number}: {describe_action(action)} "
                            f"Q={action_score:.3f}, search={search_score:.3f}; "
                            f"own {state.pawns[current_player]} "
                            f"path {own_distance_before}->{own_distance_after}; "
                            f"opponent {state.pawns[opponent]} path "
                            f"{opponent_distance_before}->{opponent_distance_after}; "
                            f"searched {len(searched_actions)}/{len(ranked_actions)} "
                            f"root candidates: {searched_summary}"
                        )
                        if is_local_game:
                            local_player = 1 - local_player
                        _pause_after_action(
                            page,
                            rng,
                            delay,
                            next_state.walls_left[current_player],
                        )
                        continue

                    if rng.random() < 0.5:
                        attempted, placed = place_random_wall(
                            page, rng, PlaywrightTimeoutError
                        )
                        if placed:
                            LOGGER.info("Placed a random barricade.")
                            _pause_after_action(
                                page,
                                rng,
                                delay,
                                state.walls_left[current_player] - 1,
                            )
                            continue
                        if attempted:
                            LOGGER.info(
                                "No random barricade placement was accepted; moving instead."
                            )

                    rng.choice(moves).click()
                    LOGGER.info(
                        "Moved to a random legal square (%s available).", len(moves)
                    )
                    _pause_after_action(
                        page, rng, delay, state.walls_left[current_player]
                    )
                    continue

                page.wait_for_timeout(500)
        finally:
            browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play Barricade computer or local games with random moves or a trained model."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Computer or local game URL")
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Fixed seconds between moves; default is random 2-6 seconds",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Trained DQN checkpoint; omit to use the random-move bot",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    args = parser.parse_args()
    if args.delay is not None and args.delay < 0:
        parser.error("--delay must be zero or greater")
    try:
        validate_game_url(args.url)
    except ValueError as error:
        parser.error(str(error))

    try:
        run(args.url, args.delay, args.checkpoint, args.device)
    except KeyboardInterrupt:
        LOGGER.info("Bot stopped.")


if __name__ == "__main__":
    main()
