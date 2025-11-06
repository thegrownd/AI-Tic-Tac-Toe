import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
import tkinter as tk
import random
from typing import List, Tuple, Optional

BOARD_SIZE = 3
INPUT_SIZE = BOARD_SIZE * BOARD_SIZE
MODEL_PATH = 'tictactoe_classifier_model.pth'
CSV_PATH = 'TicTacBom.csv'
LABEL_MAP = {'win': 0, 'loss': 1, 'draw': 2}
PLAYER_SYMBOLS = {'X': 1.0, 'O': -1.0, ' ': 0.0}

def load_and_process_data(csv_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    print(f"Loading dataset from {csv_path}...")
    
    try:
        df = pd.read_csv(csv_path, header=None, on_bad_lines='skip')
        
        features = []
        labels = []
        
        for _, row in df.iloc[1:].iterrows():
            moves_and_label = row.dropna().astype(str).tolist()
            if not moves_and_label:
                continue
                
            label_str = moves_and_label.pop().lower()
            moves = moves_and_label
            board = [' '] * INPUT_SIZE

            for i, move in enumerate(moves):
                if move.isdigit():
                    pos = int(move)
                    player = 'X' if i % 2 == 0 else 'O'
                    if 0 <= pos < INPUT_SIZE:
                        board[pos] = player

            board_vector = [PLAYER_SYMBOLS[cell] for cell in board]
            
            if label_str in LABEL_MAP:
                features.append(board_vector)
                labels.append(LABEL_MAP[label_str])
        
        print(f"Successfully processed {len(features)} samples.")
        return torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return torch.tensor([]), torch.tensor([])

class TicTacToeClassifier(nn.Module):
    def __init__(self, input_size: int = INPUT_SIZE, hidden_size: int = 128, output_size: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

class AIPlayer:
    def __init__(self, model: TicTacToeClassifier):
        self.model = model
        self.model.eval()
    
    def find_winning_move(self, board: List[str], player: str) -> Optional[int]:
        for move in range(INPUT_SIZE):
            if board[move] == ' ':
                temp_board = board.copy()
                temp_board[move] = player
                if self._check_win(temp_board, player):
                    return move
        return None
    
    def _check_win(self, board: List[str], player: str) -> bool:
        for i in range(0, INPUT_SIZE, BOARD_SIZE):
            if all(board[i+j] == player for j in range(BOARD_SIZE)):
                return True

        for i in range(BOARD_SIZE):
            if all(board[i+j*BOARD_SIZE] == player for j in range(BOARD_SIZE)):
                return True

        if all(board[i] == player for i in [0, 4, 8]):
            return True
        if all(board[i] == player for i in [2, 4, 6]):
            return True
        return False
    
    def choose_move(self, board: List[str]) -> int:
        available_moves = [i for i, cell in enumerate(board) if cell == ' ']
        if not available_moves:
            return -1

        winning_move = self.find_winning_move(board, 'O')
        if winning_move is not None:
            return winning_move

        blocking_move = self.find_winning_move(board, 'X')
        if blocking_move is not None:
            return blocking_move

        best_move = -1
        best_score = -float('inf')
        
        for move in available_moves:
            temp_board = board.copy()
            temp_board[move] = 'O'

            board_vector = [PLAYER_SYMBOLS[cell] for cell in temp_board]
            board_tensor = torch.tensor(board_vector, dtype=torch.float32).unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.model(board_tensor)
                win_prob = torch.softmax(outputs, dim=1)[0][LABEL_MAP['win']].item()
                
            if win_prob > best_score:
                best_score = win_prob
                best_move = move
        
        return best_move if best_move != -1 else random.choice(available_moves)

class TicTacToeGame:
    def __init__(self):
        self.BOARD_SIZE = BOARD_SIZE
        self.reset_game()
    
    def reset_game(self):
        self.board = [' '] * INPUT_SIZE
        self.current_player = 'X'
        self.game_over = False
        self.winner = None
    
    def make_move(self, position: int) -> bool:
        if self.game_over or position < 0 or position >= INPUT_SIZE or self.board[position] != ' ':
            return False
            
        self.board[position] = self.current_player
        self._update_game_state()
        return True
    
    def _update_game_state(self):
        if self._check_win(self.current_player):
            self.game_over = True
            self.winner = self.current_player
        elif self._check_draw():
            self.game_over = True
            self.winner = 'Draw'
    
    def _check_win(self, player: str) -> bool:
        for i in range(0, INPUT_SIZE, BOARD_SIZE):
            if all(self.board[i+j] == player for j in range(BOARD_SIZE)):
                return True
        for i in range(BOARD_SIZE):
            if all(self.board[i+j*BOARD_SIZE] == player for j in range(BOARD_SIZE)):
                return True
        if all(self.board[i] == player for i in [0, 4, 8]):
            return True
        if all(self.board[i] == player for i in [2, 4, 6]):
            return True
        return False
    
    def _check_draw(self) -> bool:
        return ' ' not in self.board
    
    def switch_player(self):
        self.current_player = 'O' if self.current_player == 'X' else 'X'

class TicTacToeGUI:
    def __init__(self, master: tk.Tk, model: TicTacToeClassifier):
        self.master = master
        self.game = TicTacToeGame()
        self.ai = AIPlayer(model)
        
        self._setup_ui()
        self._start_new_game()
    
    def _setup_ui(self):
        self.master.title("Tic-Tac-Toe AI Classifier")
        self.master.resizable(False, False)

        self.status_label = tk.Label(
            self.master, 
            text="", 
            font=('Arial', 14, 'bold'),
            pady=10
        )
        self.status_label.pack()
        self.board_frame = tk.Frame(self.master)
        self.board_frame.pack(pady=10)
        self.buttons = []

        for i in range(INPUT_SIZE):
            row, col = divmod(i, BOARD_SIZE)
            button = tk.Button(
                self.board_frame,
                text=" ",
                font=('Arial', 24, 'bold'),
                width=4,
                height=2,
                command=lambda idx=i: self._on_button_click(idx)
            )
            button.grid(row=row, column=col, padx=2, pady=2)
            self.buttons.append(button)

        self.control_frame = tk.Frame(self.master)
        self.control_frame.pack(pady=10)  
        self.new_game_button = tk.Button(
            self.control_frame,
            text="New Game",
            command=self._start_new_game,
            font=('Arial', 12)
        )
        self.new_game_button.pack(side=tk.LEFT, padx=5)
        
        self.exit_button = tk.Button(
            self.control_frame,
            text="Exit",
            command=self.master.quit,
            font=('Arial', 12)
        )
        self.exit_button.pack(side=tk.LEFT, padx=5)
    
    def _start_new_game(self):
        self.game.reset_game()
        self._update_board()
        self._update_status()

        if random.choice([True, False]):
            self._ai_move()
    
    def _on_button_click(self, position: int):
        if self.game.game_over or self.game.current_player != 'X':
            return
            
        if self.game.make_move(position):
            self._update_board()
            self._update_status()
            
            if not self.game.game_over:
                self.game.switch_player()
                self._update_status()
                self.master.after(500, self._ai_move)
    
    def _ai_move(self):
        if self.game.game_over or self.game.current_player != 'O':
            return
            
        self.status_label.config(text="AI is thinking...")
        self.master.update()
        
        move = self.ai.choose_move(self.game.board)
        if move != -1 and self.game.make_move(move):
            self._update_board()
            self._update_status()
            
            if not self.game.game_over:
                self.game.switch_player()
                self._update_status()
    
    def _update_board(self):
        for i in range(INPUT_SIZE):
            text = self.game.board[i]
            self.buttons[i].config(
                text=text,
                state='disabled' if text != ' ' else 'normal',
                disabledforeground='red' if text == 'O' else 'blue'
            )
    
    def _update_status(self):
        if self.game.game_over:
            if self.game.winner == 'Draw':
                self.status_label.config(text="Game Over: Draw!", fg='orange')
            else:
                winner = "Player" if self.game.winner == 'X' else "AI"
                self.status_label.config(text=f"Game Over: {winner} wins!", fg='green' if winner == 'Player' else 'red')
        else:
            player = "Player (X)" if self.game.current_player == 'X' else "AI (O)"
            self.status_label.config(text=f"Current Player: {player}", fg='black')

def main():
    X, y = load_and_process_data(CSV_PATH)
    if len(X) == 0:
        print("Failed to load data. Exiting.")
        return
    
    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = TicTacToeClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n--- Training Model ---")
    num_epochs = 20
    best_val_acc = 0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss/len(train_loader):.4f} - "
              f"Val Loss: {val_loss/len(val_loader):.4f} - "
              f"Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"Saved new best model with val acc: {val_acc:.4f}")

    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            y_true.extend(labels.tolist())
            y_pred.extend(predicted.tolist())
    
    print("\n--- Final Evaluation ---")
    print(f"Validation Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=list(LABEL_MAP.keys())))

    root = tk.Tk()
    gui = TicTacToeGUI(root, model)
    root.mainloop()

if __name__ == "__main__":
    main()