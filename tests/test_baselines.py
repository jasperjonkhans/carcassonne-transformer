import unittest
from unittest.mock import patch

import numpy as np

from carcassonne import Action, Game
from src.learners.baselines import dinoboard, resnet
from src.learners.baselines.dinoboard import _encode as tokens
from src.learners.baselines.resnet import _center, _encode as planes
from src.learners.baselines.turn import Turn
from src.learners.baselines.weights import DIRECTORY, MODELS


class BaselineTests(unittest.TestCase):
    def test_feature_frames_before_and_after_a_claim(self):
        game = Game(seed=5)
        turn = Turn(game.state)
        self.assertEqual(turn.board[0, 0].edges, "CRFR")
        turn.place(((-1, 0), 1))
        self.assertEqual(turn.choices[0], Action(1, 0, 1, 0))
        self.assertEqual(turn.choices[7], Action(1, 0, 1, 9))
        # The unscored city now spans two tiles with one end open.
        features, _ = tokens(turn)
        current = features.reshape(-1, 94)[1, 7:]
        np.testing.assert_allclose(current[9:15], [1, 1, 0.2, 0.1, 0, 0])
        board, scalars = planes(turn, _center(turn))
        self.assertEqual(board[77, 11, 12], 1)
        self.assertEqual(scalars[7:9], (False, True))
        self.assertEqual(len(game.state.board), 1)

        turn = Turn(game.step(turn.choices[0]))
        self.assertEqual(turn.claims[-1, 0], (1, 0))  # now the opponent's claim
        features, anchors = tokens(turn)
        city = features.reshape(-1, 94)[2 + anchors[-1, 0], 7:]
        np.testing.assert_array_equal(city[6:10], [1, 0, 1, 1])
        board, _ = planes(turn, _center(turn))
        self.assertEqual(board[36, 11, 12], 1)

    def test_farmer_beside_completed_city_counts_once(self):
        game = Game(seed=127)
        turn = Turn(game.step(Action(1, 0, 1, 9)))
        self.assertEqual(turn.scores, (0, 0))
        features, _ = tokens(turn)
        # The opponent's farmer touches both halves of the same completed city.
        np.testing.assert_allclose(features[0, 10:13], [0, 0.03, -0.06])
        board, _ = planes(turn, _center(turn))
        self.assertEqual(board[48, 11, 12], 1)  # opponent, bottom-right corner

    def test_transformer_excludes_discarded_tiles_from_bag(self):
        game = Game(seed=26)
        for index in (11, 6, 13, 6, 38, 7):
            state = game.step(game.state.actions[index])
        features, _ = tokens(Turn(state))
        global_token = features[0, 7:]
        self.assertEqual(global_token[12 + 2], 0)
        self.assertAlmostEqual(float(global_token[36]), 1 / 5)
        self.assertEqual(round(global_token[12:36].sum() * 9), state.remaining)

    @patch("src.learners.baselines.resnet._logits")
    def test_cnn_maps_equivalent_rotations_and_sides_and_masks_illegal_moves(
        self, logits
    ):
        place = np.zeros(2511)
        place[0] = 100  # unreachable corner
        place[(11 * 25 + 12) * 4 + 3] = 1  # same as rotation 1
        claim = np.zeros(2511)
        claim[2505] = 100  # no monastery
        claim[2503] = 1  # south and north are one city
        logits.side_effect = [place, claim]
        self.assertEqual(resnet(Game(seed=5).state), Action(1, 0, 1, 0))

    def test_two_player_check_before_inference(self):
        state = Game(players=3).state
        for policy in (dinoboard, resnet):
            with self.assertRaisesRegex(ValueError, "two players"):
                policy(state)


@unittest.skipUnless(
    all((DIRECTORY / name).is_file() for name in MODELS),
    "download weights with uv run python -m src.learners.baselines",
)
class CheckpointTests(unittest.TestCase):
    def test_real_policies_one_full_game(self):
        game = Game(seed=427)
        self.assertEqual(dinoboard(game.state), Action(-1, 0, 0, 12))
        self.assertEqual(resnet(game.state), Action(-1, 0, 2, 12))
        while not game.state.done:
            policy = (dinoboard, resnet)[game.state.player]
            game.step(policy(game.state))
        self.assertEqual(len(game.state.board) + len(game.state.discarded), 72)
        for policy in (dinoboard, resnet):
            with self.assertRaisesRegex(ValueError, "game is over"):
                policy(game.state)

    def test_board_wider_than_both_native_windows(self):
        game = Game(seed=0)
        while game.state.remaining:
            game.step(max(game.state.actions, key=lambda a: a.x))
        state = game.state
        self.assertGreater(state.board[-1].x - state.board[0].x, 25)
        for policy in (dinoboard, resnet):
            self.assertIn(policy(state), state.actions)
