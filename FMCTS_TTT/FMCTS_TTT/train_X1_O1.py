import DQLAgent_TTT
from DQLAgent_TTT import DQLAgent, train_offensive, train_defensive, test_offensive, test_defensive
import Gym_TTT
from Gym_TTT import TicTacToeEnv
import MCTS_TTT
from MCTS_TTT import TicTacToeBoard, MCTSNode, MCTS
import FMCTS_TTT

# Train defensive playing scenario
init_turn = "X"
fmcts_iter = 100
env = TicTacToeEnv(init_board=TicTacToeBoard(init_turn), fmcts_iter=fmcts_iter)
mcts_iter = 100
state_size = env.observation_space.shape
action_size = env.action_space.n

batch_size = 32
num_episodes = 10

agent = DQLAgent(state_size, action_size)

train_agent, train_O_win, train_X_win, train_tie, train_O_win_percent, train_X_win_percent, train_tie_percent, train_rewards, train_loss = train_defensive(env, init_turn, fmcts_iter, mcts_iter, agent, num_episodes, batch_size)