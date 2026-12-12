Chess960 Bot

A Python-based Chess960 engine built using python-chess. The bot combines iterative-deepening Principal Variation Search (PVS), alpha-beta pruning, advanced move ordering, and a handcrafted tapered evaluation function to make decisions under strict time constraints.

Features

* Iterative Deepening: Progressively searches deeper while keeping track of the best move.
* Principal Variation Search (PVS): Uses null-window searches to reduce unnecessary exploration.
* Alpha-Beta Pruning: Eliminates branches that cannot influence the final decision.
* Transposition Table: Stores previously evaluated positions to avoid redundant searches.
* Static Exchange Evaluation (SEE): Estimates the material outcome of captures.
* Null Move Pruning: Reduces search in positions where passing is unlikely to change the outcome.
* Late Move Reductions (LMR): Searches less promising quiet moves at reduced depth.
* Razoring and Futility Pruning: Avoids unnecessary searches at shallow depths.
* Quiescence Search: Extends tactical sequences to avoid evaluating unstable positions.
* Advanced Move Ordering: Combines TT moves, SEE, killer moves, countermoves, and history heuristics.

Evaluation Function

The engine uses a handcrafted tapered evaluation function with separate middlegame and endgame scores.

Its evaluation considers:

* Material and Piece-Square Tables: Piece values and positional bonuses based on square occupancy.
* Pawn Structure: Isolated, doubled, connected, backward, and passed pawns.
* King Safety: Pawn shields, exposed files, and enemy pawn attacks.
* Piece Mobility: Available squares and activity for knights, bishops, rooks, and queens.
* Knight Outposts: Rewards advanced, pawn-supported knights.
* Bishop Pair: Bonuses for retaining both bishops.
* Rook Placement: Bonuses for open files, semi-open files, and seventh-rank activity.
* Passed Pawns: Advancement bonuses and king-distance considerations.
* King Attacks and Threats: Evaluates attacks against enemy pieces and the opposing king.

The middlegame and endgame scores are interpolated according to the remaining material using a game-phase calculation.

Performance Optimisations

* Bitboard-based evaluation and attack calculations.
* Precomputed piece-square tables, attack masks, square distances, and LMR values.
* Transposition, evaluation, pawn-structure, and king-safety caches.
* Bounded cache sizes with batch eviction.
* Reduced overhead through local variable binding and disabled garbage collection during search.
* Periodic time checks to minimise search overhead.

Search Architecture

The main search is implemented in the Searcher class.

It maintains:

* Transposition table entries.
* Killer moves and countermoves.
* History heuristic scores.
* Repetition tracking.
* Previous-move information.
* Search statistics.

The engine uses aspiration windows during iterative deepening to improve search efficiency. If the time limit is reached, it returns the best available move.

Chess960 Support

The engine uses python-chess for board representation, legal move generation, attack detection, and Chess960 castling.

It supports Chess960 positions and includes handling for variant-specific terminal conditions.

Usage

Requirements

* Python 3
* python-chess

Install the dependency:

pip install python-chess

Running the Engine

The main interface is:

move = get_move(board, time_limit)

Example:

import chess
board = chess.Board.from_chess960_pos(518)
move = get_move(board, 2.0)
if move is not None:
    print(move.uci())
    board.push(move)

Search Statistics

The engine exposes search statistics through LAST_STATS:

{
    "depth": 8,
    "nodes": 125000,
    "time": 1.6,
    "nps": 78125.0
}

* depth: Last completed search depth.
* nodes: Total nodes searched.
* time: Time taken in seconds.
* nps: Nodes searched per second.

Future Improvements

* More advanced king safety and pawn structure evaluation.
* Improved transposition table replacement policies.
* Incremental evaluation.
* Better pruning and reduction tuning.
* Self-play testing and evaluation parameter tuning.
* Further optimisation of Python-level search overhead.

⸻

Built with Python and python-chess.
