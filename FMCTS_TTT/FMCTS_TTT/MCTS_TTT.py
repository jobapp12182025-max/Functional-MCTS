import numpy as np
import random
import math
from scipy.interpolate import lagrange

class TicTacToeBoard:
    """
    TicTacToeBoard is used to update the board in MCTS repetitions and
    supervise the status of the entire board.
    """

    def __init__(self, turn):
        self.board = [[None for _ in range(3)] for _ in range(3)]
        self.turn = turn

    def copy(self):
        new_board = TicTacToeBoard(self.turn)
        new_board.board = [row.copy() for row in self.board]
        new_board.turn = self.turn
        return new_board

    def legal_moves(self):
        moves = []
        for row in range(3):
            for col in range(3):
                if self.board[row][col] is None:
                    moves.append((row,col))
        return moves

    def push(self, move):
        """
        Push next move and change the turn.
        """
        row, col = move
        if self.board[row][col] is None:
            self.board[row][col] = self.turn
            self.turn = "O" if self.turn == "X" else "X"

    def node_num(self):
        """
        Convert board configuration to a specific state number.
        """
        node_num=0

        for row in range(3):
            for col in range(3):
                if self.board[row][col] == "X":
                    node_num +=  3 ** (3 * row + col)
                elif self.board[row][col] == "O":
                    node_num +=  2 * 3 ** (3 * row + col)
                    
        return node_num
    
    def is_game_over(self):
        return self.is_win("X") or self.is_win("O") or self.is_draw()

    def is_win(self, turn):
        
        for row in self.board:
            if row[0] == row[1] == row[2] == turn:
                return True
        
        for col in range(3):
            if self.board[0][col] == self.board[1][col] == self.board[2][col] == turn:
                return True
        
        if self.board[0][0] == self.board[1][1] == self.board[2][2] == turn:
            return True
        
        if self.board[0][2] == self.board[1][1] == self.board[2][0] == turn:
            return True
        
        return False
    
    def is_draw(self):
        return all(cell is not None for row in self.board for cell in row)

    def __str__(self):
        return "\n".join(" ".join(cell or "." for cell in row) for row in self.board)
    
class MCTSNode:
    """
    MCTSNode saves the heuristic policy of deciding which is the best node 
    according to MCTS' experiences.
    """

    def __init__(self, board, parent=None):
        self.board = board
        self.parent = parent
        self.children = []
        self.wins = 0
        self.visits = 0

    def expand(self):
        """
        Expand the tree with a random child node of the current state.
        """
        for move in self.board.legal_moves():
            if move not in self.children:
                child_board = self.board.copy()
                child_board.push(move)
                self.children.append(MCTSNode(child_board, parent=self))
        return random.choice(self.children)

    def update(self, result):
        self.visits += 1
        self.wins += result
        
    def is_fully_expanded(self):
        return len(self.children) == len(list(self.board.legal_moves()))

    def best_child(self, c_param=1.4):
        """
        UCT-weight used to balance exploration/exploitation dilemma in MCTS.
        """
        choices_weights = [
            (c.wins / c.visits) + c_param * math.sqrt((2 * math.log(self.visits) / c.visits)) if c.visits > 0 else float("inf")
            for c in self.children
        ]

        return self.children[choices_weights.index(max(choices_weights))]

class MCTS:
    """
    MCTS unifies TicTacToeBoard and MCTSNode, applies iterations and updates on TicTacToe boards.
    """

    def mcts_search(root, iterations):
        """
        Outputs the best move according to the UCT algorithm.
        """
        
        for _ in range(iterations):
            # Selection and Expansion Phase
            node = root
            while not node.board.is_game_over():
                if node.is_fully_expanded():
                    node = node.best_child()
                else:
                    node = node.expand()
            # Simulation Phase
            current = node
            while not current.board.is_game_over():
                possible_moves = current.board.legal_moves()
                move = random.choice(possible_moves)
                current.board.push(move)
            # Backpropogate Phase
            result = 1 if current.board.is_win("X") or current.board.is_win("O") else 0
            while node is not None:
                node.update(result)
                node = node.parent
                result = -result

        return root.best_child()


    def recover_position(parent_state, mcts_state, turn):
        """
        Determine the position of the move made by the agent on the board
        according to the difference between parent_node number and mcts_node number.
        """
        position = 0

        if turn == "X":
            difference = abs(mcts_state - parent_state) / 2
        else:
            difference = abs(mcts_state - parent_state)
        
        while difference != 1:
            difference /= 3
            position += 1
        
        return position
