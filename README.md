# AI Tic-Tac-Toe

A desktop Tic-Tac-Toe game that trains a PyTorch classifier from move-sequence data and uses it to choose moves against a human player.

## Requirements

- Python 3
- PyTorch, pandas, and scikit-learn
- Tkinter for the desktop interface (on some Linux distributions, install it with the system package manager)

Install the Python packages in your environment:

```sh
python -m pip install torch pandas scikit-learn
```

## Run

Run the program from the repository directory so it can find `TicTacBom.csv`:

```sh
python main.py
```

The script loads the move data from `TicTacBom.csv`, trains the classifier, saves the best model to `tictactoe_classifier_model.pth`, and opens the game window. Training currently runs for 20 epochs each time the program starts.

## Dataset format

`TicTacBom.csv` is the dataset selected by `main.py`. It has a header row with move columns followed by a `CLASS` column. Moves are numbered from `0` to `8` in row-major order:

```text
0 1 2
3 4 5
6 7 8
```

The final class for each row must be `win`, `loss`, or `draw`. `TicTacToe.csv` is also included in the repository, but the current script does not load it.
