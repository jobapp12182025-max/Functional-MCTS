from collections import deque
import numpy as np
import random
import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

import MCTS_TTT, FMCTS_TTT
from MCTS_TTT import TicTacToeBoard, MCTSNode, MCTS
from FMCTS_TTT import FMCTS

class DQLAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.99  # discount rate
        self.epsilon = 1.0 # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.99
        self.learning_rate = 0.001
        self.model = self._build_model()
        self.loss_values = []  # list to store loss values

    def _build_model(self):
        """
        Build a neural network model for the Deep Q Learning agent.
        """
        model = Sequential()
        model.add(Flatten(input_shape=(self.state_size)))
        model.add(Dense(24, activation="relu"))
        model.add(Dense(24, activation="relu"))
        model.add(Dense(self.action_size, activation="linear"))
        model.compile(loss="mse", optimizer=Adam(learning_rate=self.learning_rate))
        return model

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return np.random.choice(self.action_size)
        act_values = self.model.predict(state)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        """
        Replay the memory and train the taget value function model.
        """
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = reward
            if not done:
                target = reward + self.gamma * np.amax(self.model.predict(next_state)[0])
            target_f = self.model.predict(state)
            target_f[0][action] = target
            history = self.model.fit(state, target_f, epochs=1, verbose=0)
            self.loss_values.append(history.history['loss'][0])  # append loss value
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# Train the Deep Q Learning agent for the offensive playing scenario.
def train_offensive(env, init_turn, fmcts_iter, mcts_iter, agent, num_episodes, batch_size):

    state_size = env.observation_space.shape

    reward_values = []
    loss_values = []
    tie = 0
    tie_list = []
    tie_percent = []
    O_wins = 0
    O_win_list = []
    O_win_percent = []
    X_wins = 0
    X_win_list = []
    X_win_percent = []

    for episode in range(num_episodes):
        state = env.reset(init_board=TicTacToeBoard(init_turn), fmcts_iter=fmcts_iter)
        state = np.reshape(state, [1, state_size[0], state_size[1]])
        done = False
        next_board = None #Offensive
        #next_board, n_node = FMCTS.mcts_move(TicTacToeBoard("X"), mcts_iter) #Defensive
        total_reward = 0

        while not done:

            action = agent.act(state)
            state_copy = state.copy()
            next_state, next_board, reward, done, draw, X_win, O_win, count = env.step(action, next_board)
            next_state = np.reshape(next_state, [1, state_size[0], state_size[1]])
            next_state_copy = next_state.copy()
            agent.remember(state_copy, action, reward, next_state_copy, done)
            state = next_state
            board = next_board
            total_reward += reward

            if done:
                break

            next_board, next_node = FMCTS_TTT.mcts_move(board, mcts_iter)
            done = next_board.is_game_over()

            if done:
                draw = next_board.is_draw()
                X_win = next_board.is_win("X")
                O_win = next_board.is_win("O")
                if X_win == True:
                    total_reward -= 100
                elif O_win == True:
                    total_reward += 100
                elif draw == True and O_win == False and X_win == False:
                    total_reward -= 100 #Offensive Draw
                    #total_reward += 100 #Defensive Draw
                break

        if len(agent.memory) > batch_size:
            agent.replay(batch_size)
            minibatch_loss = agent.loss_values[-batch_size:]
            loss_mean = np.mean(minibatch_loss)
            loss_values.append(loss_mean)

        if O_win == True:
            O_wins += 1
        elif X_win == True:
            X_wins += 1 
        elif draw == True:
            tie += 1
        O_win_list.append(O_wins)
        X_win_list.append(X_wins)
        tie_list.append(tie)

        O_win_percent.append(O_wins / (episode + 1) * 100)
        X_win_percent.append(X_wins / (episode + 1) * 100)
        tie_percent.append(tie / (episode + 1) * 100)

        reward_values.append(total_reward)
        print("Episode:", episode + 1, "Total Reward:", total_reward, "e:", agent.epsilon)
    
    return agent, O_win_list, X_win_list, tie_list, O_win_percent, X_win_percent, tie_percent, reward_values, loss_values

# Train the Deep Q Learning agent for defensive playing scenario.
def train_defensive(env, init_turn, fmcts_iter, mcts_iter, agent, num_episodes, batch_size):

    state_size = env.observation_space.shape

    reward_values = []
    loss_values = []
    tie = 0
    tie_list = []
    tie_percent = []
    O_wins = 0
    O_win_list = []
    O_win_percent = []
    X_wins = 0
    X_win_list = []
    X_win_percent = []

    for episode in range(num_episodes):
        state = env.reset(init_board=TicTacToeBoard(init_turn), fmcts_iter=fmcts_iter)
        state = np.reshape(state, [1, state_size[0], state_size[1]])
        done = False
        #next_board = None #Offensive
        next_board, n_node = FMCTS.mcts_move(TicTacToeBoard(init_turn), mcts_iter) #Defensive
        total_reward = 0

        while not done:

            action = agent.act(state)
            state_copy = state.copy()
            next_state, next_board, reward, done, draw, X_win, O_win, count = env.step(action, next_board)
            next_state = np.reshape(next_state, [1, state_size[0], state_size[1]])
            next_state_copy = next_state.copy()
            agent.remember(state_copy, action, reward, next_state_copy, done)
            state = next_state
            board = next_board
            total_reward += reward

            if done:
                break

            next_board, next_node = FMCTS.mcts_move(board, mcts_iter)
            done = next_board.is_game_over()

            if done:
                draw = next_board.is_draw()
                X_win = next_board.is_win("X")
                O_win = next_board.is_win("O")
                if X_win == True:
                    total_reward -= 100
                elif O_win == True:
                    total_reward += 100
                elif draw == True and O_win == False and X_win == False:
                    #total_reward -= 100 #Offensive Draw
                    total_reward += 100 #Defensive Draw
                break

        if len(agent.memory) > batch_size:
            agent.replay(batch_size)
            minibatch_loss = agent.loss_values[-batch_size:]
            loss_mean = np.mean(minibatch_loss)
            loss_values.append(loss_mean)

        if O_win == True:
            O_wins += 1
        elif X_win == True:
            X_wins += 1 
        elif draw == True:
            tie += 1
        O_win_list.append(O_wins)
        X_win_list.append(X_wins)
        tie_list.append(tie)

        O_win_percent.append(O_wins / (episode + 1) * 100)
        X_win_percent.append(X_wins / (episode + 1) * 100)
        tie_percent.append(tie / (episode + 1) * 100)

        reward_values.append(total_reward)
        print("Episode:", episode + 1, "Total Reward:", total_reward, "e:", agent.epsilon)
    
    return agent, O_win_list, X_win_list, tie_list, O_win_percent, X_win_percent, tie_percent, reward_values, loss_values

# Test the Deep Q Learning agent for the offensive playing scenario.
def test_offensive(env, init_turn, fmcts_iter, mcts_iter, agent, num_episodes):
    
    state_size = env.observation_space.shape

    tie = 0
    tie_list = []
    tie_percent = []
    O_wins = 0
    O_win_list = []
    O_win_percent = []
    X_wins = 0
    X_win_list = []
    X_win_percent = []

    for episode in range(num_episodes):
        state = env.reset(init_board=TicTacToeBoard(init_turn), fmcts_iter=fmcts_iter)
        state = np.reshape(state, [1, state_size[0], state_size[1]])
        done = False
        next_board = None #Offensive
        #next_board, n_node = FMCTS.mcts_move(TicTacToeBoard("X"), mcts_iter) #Defensive
        total_reward = 0

        while not done:
            action = agent.act(state)
            next_state, next_board, reward, done, draw, X_win, O_win, count = env.step(action, next_board)
            next_state = np.reshape(next_state, [1, state_size[0], state_size[1]])
            state = next_state
            board = next_board
            total_reward += reward

            if done == True:
                break

            next_board, n_node = FMCTS.mcts_move(board, mcts_iter)
            done = next_board.is_game_over()

            if done:
                draw = next_board.is_draw()
                X_win = next_board.is_win("X")
                O_win = next_board.is_win("O")
                if X_win == True:
                    total_reward -= 100
                elif O_win == True:
                    total_reward += 100
                elif draw == True and O_win == False and X_win == False:
                    total_reward -= 100 #Offensive Draw
                    #total_reward += 100 #Defensive Draw
                break

        if O_win == True:
            O_wins += 1
        elif X_win == True:
            X_wins += 1 
        elif draw == True:
            tie += 1
        O_win_list.append(O_wins)
        X_win_list.append(X_wins)
        tie_list.append(tie)

        O_win_percent.append((O_wins / (episode + 1)) * 100)
        X_win_percent.append((X_wins / (episode + 1)) * 100)
        tie_percent.append((tie / (episode + 1)) * 100)

    return O_win_list, X_win_list, tie_list, O_wins, X_wins, tie, O_win_percent, X_win_percent, tie_percent, total_reward

# Test the Deep Q Learning agent for the defensive playing scenario.
def test_defensive(env, init_turn, fmcts_iter, mcts_iter, agent, num_episodes):
    
    state_size = env.observation_space.shape

    tie = 0
    tie_list = []
    tie_percent = []
    O_wins = 0
    O_win_list = []
    O_win_percent = []
    X_wins = 0
    X_win_list = []
    X_win_percent = []

    for episode in range(num_episodes):
        state = env.reset(init_board=TicTacToeBoard(init_turn), fmcts_iter=fmcts_iter)
        state = np.reshape(state, [1, state_size[0], state_size[1]])
        done = False
        #next_board = None #Offensive
        next_board, n_node = FMCTS_TTT.mcts_move(TicTacToeBoard(init_turn), mcts_iter) #Defensive
        total_reward = 0

        while not done:
            action = agent.act(state)
            next_state, next_board, reward, done, draw, X_win, O_win, count = env.step(action, next_board)
            next_state = np.reshape(next_state, [1, state_size[0], state_size[1]])
            state = next_state
            board = next_board
            total_reward += reward

            if done == True:
                break

            next_board, n_node = FMCTS.mcts_move(board, mcts_iter)
            done = next_board.is_game_over()

            if done:
                draw = next_board.is_draw()
                X_win = next_board.is_win("X")
                O_win = next_board.is_win("O")
                if X_win == True:
                    total_reward -= 100
                elif O_win == True:
                    total_reward += 100
                elif draw == True and O_win == False and X_win == False:
                    #total_reward -= 100 #Offensive Draw
                    total_reward += 100 #Defensive Draw
                break

        if O_win == True:
            O_wins += 1
        elif X_win == True:
            X_wins += 1 
        elif draw == True:
            tie += 1
        O_win_list.append(O_wins)
        X_win_list.append(X_wins)
        tie_list.append(tie)

        O_win_percent.append((O_wins / (episode + 1)) * 100)
        X_win_percent.append((X_wins / (episode + 1)) * 100)
        tie_percent.append((tie / (episode + 1)) * 100)

    return O_win_list, X_win_list, tie_list, O_wins, X_wins, tie, O_win_percent, X_win_percent, tie_percent, total_reward