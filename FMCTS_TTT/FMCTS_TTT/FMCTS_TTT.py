
import numpy as np
from scipy.interpolate import lagrange

import MCTS_TTT
from MCTS_TTT import MCTSNode, MCTS

class FMCTS:
    def mcts_move(board, iterations):
        """
        Outputs MCTS predictive move given a game board and number of iterations.
        """
        # Input for MCTS 
        mcts_root = MCTSNode(board)
        ### Remark: this step changes self.board.turn
        best_child = MCTS.mcts_search(mcts_root, iterations)
        # MCTS output
        mcts_choice = best_child.board.copy()
        mcts_node = mcts_choice.node_num()
    
        return mcts_choice, mcts_node
    
    def fmcts_move(state, turn):
        """
        Finds the node associated with the highest theoretical reward.
        """
        best_reward = -np.inf
        best_move = None

        for position in range(0,9):
            row, col = divmod(position, 3)

            if state[row][col] == 0:
                reward = FMCTS.reward(state, position, turn)
                
                if reward > best_reward:
                    best_reward = reward
                    best_move = position
        return best_move, best_reward
    
    def lagrange(parent_nodes, child_nodes):
        """
        Forms functional representation of a path via lagrange interpolating polynomials
        """
    
        def func(x):
            path = 0
            #Implementing Lagrange Interpolation
            for i in range(len(parent_nodes)):
                p = 1
                
                for j in range(len(parent_nodes)):
                    if i != j:
                        p = p * (x - parent_nodes[j])/(parent_nodes[i] - parent_nodes[j])
                path = path + p * child_nodes[i]  
            
            return path
        
        return func
    
    def next_func(func, board, opp_node, mcts_node, final_node):
        """
        Forms the functional representation of either the original path or deviated path
        """
        parent_nodes = []
        child_nodes = []
        
        parent_node = 0
        parent_nodes.append(parent_node)
        if board.node_num() != 0:
            child = parent_node
            while child != board.node_num():
                child = func(child)
                parent = child
                parent_nodes.append(parent)
                child_nodes.append(child)
        
        if opp_node == 0:
            parent_nodes.append(mcts_node)
            child_nodes.extend([mcts_node, final_node])
        elif opp_node != 0:
            parent_nodes.extend([opp_node, mcts_node])
            child_nodes.extend([opp_node, mcts_node, final_node])
        
        next_func = FMCTS.lagrange(parent_nodes, child_nodes)

        return next_func, parent_nodes
        
    

    def reward(board, child_position, turn):
        """
        Documents a rewarding function of each Tic-tac-toe board configuration.
        """
        
        # All winning combinations
        win_combo = [
            [(0, 0), (0, 1), (0, 2)],
            [(1, 0), (1, 1), (1, 2)],
            [(2, 0), (2, 1), (2, 2)],
            [(0, 0), (1, 0), (2, 0)],
            [(0, 1), (1, 1), (2, 1)],
            [(0, 2), (1, 2), (2, 2)],
            [(0, 0), (1, 1), (2, 2)],
            [(0, 2), (1, 1), (2, 0)]
        ]
        
        # Records the position of the possible child position
        row, col = divmod(child_position, 3)
        
        X = 1
        O = 2

        if turn == "X":
            board[row][col] = O
        elif turn == "O":
            board[row][col] = X

        ######################################################
        # Record the positions of "O"
        O_list = []
        # Total number of winning combos of "O" to start with
        O_win_combo = 8
        # Reward the board if every 2 "X"s in a row is blocked by "O"
        block_reward = 0
        win_reward = 0
        
        # Record the positions of "X"
        X_list = []
        # Total number of winning combos of "X" to start with
        X_win_combo = 8
        

        for combo in win_combo:
            
            # Counter for the remaining winning combos of "O" ("X"),
            # checks if "O" blocks and prevents "X" from winning,
            # and checks if "O" is missing only one mark to win
            O_count = 0
            X_count = 0
             
            for (r,c) in combo:
                if board[r][c] == X:
                    X_count += 1
                    X_pos = r,c
                    X_list.append(X_pos)
                elif board[r][c] == O:
                    O_count += 1
                    O_pos = r,c
                    O_list.append(O_pos)
            
            # Total number of remaining winning combos of "O"
            if X_count != 0:
                O_win_combo -= 1
            # Total number of remaining winning combos of "X"  
            if O_count != 0:
                X_win_combo -= 1
            
            # If "O" indeed blocks and prevents "X" from winning, this board configuration is rewarded with 2
            if X_count == 2 and O_count == 1:
                block_reward += 2
            else:
                block_reward += 0
            
            # If "O" wins the game, the board state is rewarded with 100 
            if O_count == 3 and X_count == 0:
                win_reward += 100
                break
            else:
                win_reward += 0
             # If "X" wins the game, the board state is punished by 100 
            if X_count == 3 and O_count == 0:
                win_reward -= 100
                break
            else:
                win_reward += 0
            
        
        # Total nonrepetitive positions of "O" on the board
        O_list = list(set(O_list))
        
        # Total nonrepetitive positions of "X" on the board
        X_list = list(set(X_list))
        
        # O_win helps calculate the possibility of current positions of "O" lead to win
        O_win = []
        
        for i in range(len(O_list)):
            
            for combo in win_combo:
                
                # no_win checks if "O" is not able to win through this combo
                no_win = 0
                
                if O_list[i] in combo:
                    for (r,c) in combo:
                        if board[r][c] == X:
                            no_win += 1
                    if no_win == 0:
                        O_win.append(combo)
        
        # Convert list to the number of the number of "O" positions in the remainning winning combos
        res = []
        [res.append(x) for x in O_win if x not in res]
        O_win = len(res)
        
        if O_win_combo != 0:
            positive_reward = O_win / O_win_combo
        else:
            positive_reward = 0
                
        
        # X_win helps calculate the possibility of current positions of "X" lead to win
        X_win = []
        
        for i in range(len(X_list)):
            
            for combo in win_combo:
                
                no_win = 0
                
                if X_list[i] in combo:
                    for (r,c) in combo:
                        if board[r][c] == O:
                            no_win += 1
                    if no_win == 0:
                        X_win.append(combo)
        
        # Convert list to the number of the number of "O" positions in the remainning winning combos
        res = []
        [res.append(x) for x in X_win if x not in res]
        X_win = len(res)
        
        if X_win_combo != 0:
            negative_reward = - X_win / X_win_combo
        else:
            negative_reward = 0
        
        #########################################################

        
        reward = positive_reward + negative_reward + block_reward + win_reward
        
        board[row][col] = 0
        
        return reward