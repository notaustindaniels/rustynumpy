// Conway's game of life on a board without borders. In Python:
//
//     import numpy as np
//
//     def step(board):
//         neighbours = np.zeros(board.shape, dtype=int)
//         for dy in (-1, 0, 1):
//             for dx in (-1, 0, 1):
//                 if (dy, dx) != (0, 0):
//                     neighbours += np.roll(board, (dy, dx), axis=(0, 1))
//         return (neighbours == 3) | (board & (neighbours == 2))
//
//     board = np.zeros((8, 8), dtype=bool)
//     board[1:4, 1:4] = [[0, 1, 0], [0, 0, 1], [1, 1, 1]]
//     for _ in range(4):
//         board = step(board)
//     for row in np.where(board, "#", "."):
//         print("".join(row))
//     print(np.argwhere(board))

use rustynumpy as np;
use rustynumpy::prelude::*;

fn step(board: &Array) -> np::Result<Array> {
    let mut neighbours = np::zeros(board.shape(), np::int64)?;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if (dy, dx) != (0, 0) {
                neighbours += np::roll(board, (dy, dx), (0, 1))?;
            }
        }
    }
    Ok(neighbours.equal(3) | board & neighbours.equal(2))
}

fn main() -> np::Result<()> {
    let mut board = np::zeros((8, 8), np::bool_)?;
    board.set((1..4, 1..4), [[0, 1, 0], [0, 0, 1], [1, 1, 1]])?;
    for _ in 0..4 {
        board = step(&board)?;
    }
    for row in &np::where_(&board, "#", ".")? {
        println!("{}", row.to_vec::<String>()?.concat());
    }
    println!("{}", np::argwhere(&board)?);
    Ok(())
}
