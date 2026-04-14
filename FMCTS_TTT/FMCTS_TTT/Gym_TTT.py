import gym
from gym import Env
from gym.spaces import Discrete,Box
import numpy as np

import MCTS_TTT, FMCTS_TTT
from MCTS_TTT import TicTacToeBoard, MCTSNode, MCTS
from FMCTS_TTT import FMCTS

class TicTacToeEnv(Env):
    """
    TicTacToeEnv is a customized Open AI Gym environment for the FMCTS algorithm.
    """

    def __init__(self, init_board, fmcts_iter):

        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(1,10))
        self.state = np.zeros((1,10))
        self.action_space = Discrete(2)
        self.func = 0
        self.iter = fmcts_iter
        self.reward = 0
        
        self.board = init_board
        self.turn = init_board.turn
        self.reward_board = np.zeros((3,3))
        self.count = 0
        
    def reset(self, init_board, fmcts_iter):
        
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(1,10))
        self.state = np.zeros((1,10))
        self.action_space = Discrete(2)
        self.func = 0
        self.iter = fmcts_iter
        self.reward = 0
        
        self.board = init_board
        self.turn = init_board.turn
        self.reward_board = np.zeros((3,3))
        self.count = 0
        
        return self.state
    
    
    def step(self, action, opp_board):
        
        if opp_board is not None:
            # Record all information associated with the opponent's board
            opp_node = opp_board.node_num()
            opp_position = MCTS.recover_position(self.board.node_num(), opp_node, "O")
            opp_reward = FMCTS.reward(self.reward_board, opp_position, "O")
            #print("Opponent's reward:", opp_reward)
            opp_move = row, col = divmod(opp_position, 3)
            self.reward_board[row][col] = 1
            self.reward += opp_reward
        else:
            opp_board = self.board
            opp_node = opp_board.node_num()
            
        # MCTS predictive move given opponent's board
        mcts_board, mcts_node = FMCTS.mcts_move(opp_board, self.iter)
        mcts_position = MCTS.recover_position(opp_node, mcts_node, "X")
        mcts_reward = FMCTS.reward(self.reward_board, mcts_position, "X")
        
        # Functional representation of the original path
        original_func, or_parent_nodes = FMCTS.next_func(self.func, self.board, opp_node, mcts_node, mcts_node)
        
        # Choose the highest reward child nodes
        mdp_position, mdp_reward = FMCTS.fmcts_move(self.reward_board, "X")
        
        if mcts_reward == mdp_reward:
            action = 0
        else:
            action = action
        
        # Continue with MCTS predictive move for "O"
        if action == 0:
            mcts_move = row, col = divmod(mcts_position, 3)
            self.reward_board[row][col] = 2
            self.reward += mcts_reward
            self.func = original_func
            self.state[:,:len(or_parent_nodes)] = or_parent_nodes
            self.board = mcts_board
        
        # Backtrack and correct for "O"
        if action == 1:
            self.count += 1 
            
            # Convert mdp_position added to the board to a node number
            mdp_node = opp_node + 2 * 3 ** (mdp_position)
            
            # Functional representation of the backtrack path
            backtrack_func, ba_parent_nodes = FMCTS.next_func(self.func, self.board, opp_node, mcts_node, opp_node)

            # Functional representation of the deviated path
            deviated_func, de_parent_nodes = FMCTS.next_func(self.func, self.board, opp_node, mdp_node, mdp_node)
            
            # Path deviations
            delta_pb = original_func(opp_node) - backtrack_func(opp_node)
            delta_dp = deviated_func(opp_node) - original_func(opp_node)
            delta_db = delta_dp + delta_pb
            
            if deviated_func(opp_node) == delta_db + backtrack_func(opp_node):
                self.func = deviated_func
                self.state[:,:len(de_parent_nodes)] = de_parent_nodes
                mdp_move = row, col = divmod(mdp_position, 3)
                if opp_board != self.board:
                    self.board.push(opp_move)
                self.board.push(mdp_move)
                self.reward_board[row][col] = 2
                self.reward += mdp_reward
            

        reward = self.reward
        done = self.board.is_game_over()
        X_win = self.board.is_win("X")
        O_win = self.board.is_win("O")

        # Associate reward to a draw board, depending on the playing scenario
        if self.board.is_draw() and not X_win and not O_win:
            if self.turn == "X": #Defensive
                reward += 100
            elif self.turn == "O": #Offensive
                reward -= 100
            draw = True
        else:
            draw = False
        

        return self.state, self.board, reward, done, draw, X_win, O_win, self.count

    def render(self):
        print(self.board)
        print("FMCTS state:", self.state)