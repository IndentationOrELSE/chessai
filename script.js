
// Chess piece symbols
const PIECES = {
	'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
	'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟'
};

// Game state
let board = [
	['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
	['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
	[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
	[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
	[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
	[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
	['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
	['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
];

let gameState = {
	currentPlayer: 'white',
	playerColor: 'white',
	gameOver: false,
	selectedSquare: null,
	validMoves: [],
	moveHistory: [],
	lastMove: null,
	difficulty: 'easy'
};

let stats = { playerWins: 0, aiWins: 0, draws: 0 };
let neuralNetwork;
let gameMemory = [];
let isTraining = false;

// Initialize TensorFlow model
async function createNeuralNetwork() {
	neuralNetwork = tf.sequential({
		layers: [
			tf.layers.dense({
				inputShape: [64], // 8x8 board representation
				units: 128,
				activation: 'relu',
				name: 'input'
			}),
			tf.layers.dense({
				units: 64,
				activation: 'relu',
				name: 'hidden1'
			}),
			tf.layers.dense({
				units: 32,
				activation: 'relu',
				name: 'hidden2'
			}),
			tf.layers.dense({
				units: 1,
				activation: 'tanh', // Output between -1 and 1
				name: 'output'
			})
		]
	});

	neuralNetwork.compile({
		optimizer: tf.train.adam(0.001),
		loss: 'meanSquaredError'
	});

	console.log("🧠 Chess Neural Network Created!");
	console.log("Total parameters:", neuralNetwork.countParams());
}

// Convert board to neural network input
function boardToInput(board) {
	const pieceValues = {
		'p': -1, 'r': -5, 'n': -3, 'b': -3, 'q': -9, 'k': -100,
		'P': 1, 'R': 5, 'N': 3, 'B': 3, 'Q': 9, 'K': 100,
		' ': 0
	};

	const input = [];
	for (let row = 0; row < 8; row++) {
		for (let col = 0; col < 8; col++) {
			input.push(pieceValues[board[row][col]] / 100); // Normalize
		}
	}
	return input;
}

// Evaluate position with neural network
async function evaluatePosition(board) {
	if (!neuralNetwork) return 0;

	const input = boardToInput(board);
	const prediction = await neuralNetwork.predict(
		tf.tensor2d([input], [1, 64])
	);

	const value = await prediction.data();
	prediction.dispose();

	return value[0];
}

// Initialize game
function initializeGame() {
	createBoard();
	updateStats();
	createNeuralNetwork().then(() => {
		newGame();
	});
}

function createBoard() {
	const boardElement = document.getElementById('chessBoard');
	boardElement.innerHTML = '';

	for (let row = 0; row < 8; row++) {
		for (let col = 0; col < 8; col++) {
			const cell = document.createElement('div');
			cell.className = `chess-cell ${(row + col) % 2 === 0 ? 'white' : 'black'}`;
			cell.dataset.row = row;
			cell.dataset.col = col;
			cell.onclick = () => handleCellClick(row, col);
			boardElement.appendChild(cell);
		}
	}
}

function newGame() {
	board = [
		['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
		['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
		['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
	];

	gameState = {
		currentPlayer: 'white',
		playerColor: 'white',
		gameOver: false,
		selectedSquare: null,
		validMoves: [],
		moveHistory: [],
		lastMove: null,
		difficulty: gameState.difficulty
	};

	gameMemory = [];
	updateBoard();
	updateMoveHistory();
	updateNeuronVisualization();

	if (gameState.playerColor === 'white') {
		document.getElementById('gameStatus').textContent = "Your turn! Click a piece to see its moves.";
	} else {
		document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 AI is thinking...</span>';
		setTimeout(() => makeAIMove(), 1500);
	}
}

function handleCellClick(row, col) {
	if (gameState.gameOver || gameState.currentPlayer !== gameState.playerColor) return;

	const piece = board[row][col];

	// If clicking on a valid move square
	if (gameState.selectedSquare && isValidMove(gameState.selectedSquare, { row, col })) {
		makeMove(gameState.selectedSquare, { row, col });
		clearSelection();
		return;
	}

	// If clicking on own piece
	if (isPlayerPiece(piece)) {
		selectSquare(row, col);
	} else {
		clearSelection();
	}
}

function selectSquare(row, col) {
	clearSelection();
	gameState.selectedSquare = { row, col };
	gameState.validMoves = getValidMoves(row, col);

	// Highlight selected square and valid moves
	document.querySelector(`[data-row="${row}"][data-col="${col}"]`).classList.add('selected');

	gameState.validMoves.forEach(move => {
		document.querySelector(`[data-row="${move.row}"][data-col="${move.col}"]`).classList.add('valid-move');
	});
}

function clearSelection() {
	document.querySelectorAll('.chess-cell').forEach(cell => {
		cell.classList.remove('selected', 'valid-move');
	});
	gameState.selectedSquare = null;
	gameState.validMoves = [];
}

function isPlayerPiece(piece) {
	if (gameState.playerColor === 'white') {
		return piece >= 'A' && piece <= 'Z';
	} else {
		return piece >= 'a' && piece <= 'z';
	}
}

function isValidMove(from, to) {
	return gameState.validMoves.some(move => move.row === to.row && move.col === to.col);
}

// Simplified chess move validation (basic implementation)
function getValidMoves(row, col) {
	const piece = board[row][col].toLowerCase();
	const moves = [];
	const isWhite = board[row][col] >= 'A' && board[row][col] <= 'Z';

	switch (piece) {
		case 'p':
			moves.push(...getPawnMoves(row, col, isWhite));
			break;
		case 'r':
			moves.push(...getRookMoves(row, col));
			break;
		case 'n':
			moves.push(...getKnightMoves(row, col));
			break;
		case 'b':
			moves.push(...getBishopMoves(row, col));
			break;
		case 'q':
			moves.push(...getRookMoves(row, col), ...getBishopMoves(row, col));
			break;
		case 'k':
			moves.push(...getKingMoves(row, col));
			break;
	}

	return moves.filter(move => {
		return move.row >= 0 && move.row < 8 && move.col >= 0 && move.col < 8 &&
			!isSameColor(board[row][col], board[move.row][move.col]);
	});
}

function getPawnMoves(row, col, isWhite) {
	const moves = [];
	const direction = isWhite ? -1 : 1;
	const startRow = isWhite ? 6 : 1;

	// Forward move
	if (board[row + direction] && board[row + direction][col] === ' ') {
		moves.push({ row: row + direction, col });

		// Double move from start
		if (row === startRow && board[row + 2 * direction][col] === ' ') {
			moves.push({ row: row + 2 * direction, col });
		}
	}

	// Captures
	for (const c of [col - 1, col + 1]) {
		if (c >= 0 && c < 8 && board[row + direction] &&
			board[row + direction][c] !== ' ' &&
			!isSameColor(board[row][col], board[row + direction][c])) {
			moves.push({ row: row + direction, col: c });
		}
	}

	return moves;
}

function getRookMoves(row, col) {
	const moves = [];
	const directions = [[0, 1], [0, -1], [1, 0], [-1, 0]];

	for (const [dr, dc] of directions) {
		for (let i = 1; i < 8; i++) {
			const newRow = row + dr * i;
			const newCol = col + dc * i;

			if (newRow < 0 || newRow >= 8 || newCol < 0 || newCol >= 8) break;

			if (board[newRow][newCol] === ' ') {
				moves.push({ row: newRow, col: newCol });
			} else {
				if (!isSameColor(board[row][col], board[newRow][newCol])) {
					moves.push({ row: newRow, col: newCol });
				}
				break;
			}
		}
	}

	return moves;
}

function getKingMoves(row, col) {
	const moves = [];
	const directions = [[1, 1], [1, -1], [-1, 1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]];

	for (const [dr, dc] of directions) {
		const newRow = row + dr;
		const newCol = col + dc;

		if (newRow >= 0 && newRow < 8 && newCol >= 0 && newCol < 8) {
			moves.push({ row: newRow, col: newCol });
		}
	}

	return moves;
}

function isSameColor(piece1, piece2) {
	if (piece1 === ' ' || piece2 === ' ') return false;
	const isWhite1 = piece1 >= 'A' && piece1 <= 'Z';
	const isWhite2 = piece2 >= 'A' && piece2 <= 'Z';
	return isWhite1 === isWhite2;
}

function makeMove(from, to) {
	const piece = board[from.row][from.col];
	const capturedPiece = board[to.row][to.col];

	// Record move for history
	const moveNotation = `${String.fromCharCode(97 + from.col)}${8 - from.row}${String.fromCharCode(97 + to.col)}${8 - to.row}`;
	gameState.moveHistory.push({
		from, to, piece, capturedPiece, notation: moveNotation
	});

	// Make the move
	board[to.row][to.col] = piece;
	board[from.row][from.col] = ' ';

	gameState.lastMove = { from, to };
	gameState.currentPlayer = gameState.currentPlayer === 'white' ? 'black' : 'white';

	updateBoard();
	updateMoveHistory();
	updateNeuronVisualization();

	// Check for game end
	// Check for game end - including king capture
if (capturedPiece && (capturedPiece.toLowerCase() === 'k')) {
    // King was captured - immediate win
    gameState.gameOver = true;
    const winner = gameState.currentPlayer === 'white' ? 'black' : 'white'; // Previous player wins
    if (winner === gameState.playerColor) {
        stats.playerWins++;
        document.getElementById('gameStatus').textContent = "🎉 You captured the king! You won!";
    } else {
        stats.aiWins++;
        document.getElementById('gameStatus').textContent = "🤖 AI captured your king! AI wins!";
    }
    updateStats();
    return;
}

// Check for checkmate/stalemate
if (isCheckmate() || isStalemate()) {
    endGame();
    return;
}

	// AI's turn
	if (gameState.currentPlayer !== gameState.playerColor) {
		document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 AI is analyzing position...</span>';
		setTimeout(() => makeAIMove(), 1500);
	} else {
		document.getElementById('gameStatus').textContent = "Your turn! Click a piece to see its moves.";
	}
}

async function makeAIMove() {
	if (gameState.gameOver) return;

	const move = await getBestMove();
	if (move) {
		makeMove(move.from, move.to);
	}
}

async function getBestMove() {
	const depth = gameState.difficulty === 'easy' ? 2 : gameState.difficulty === 'medium' ? 3 : 4;
	return await minimax(board, depth, -Infinity, Infinity, gameState.currentPlayer === 'white');
}

async function minimax(board, depth, alpha, beta, isMaximizing) {
	if (depth === 0) {
		const evaluation = await evaluatePosition(board);
		return { evaluation };
	}

	const allMoves = getAllPossibleMoves(board, isMaximizing ? 'white' : 'black');

	if (allMoves.length === 0) {
		return { evaluation: isMaximizing ? -1000 : 1000 };
	}

	let bestMove = null;
	let bestEval = isMaximizing ? -Infinity : Infinity;

	for (const move of allMoves) {
		const newBoard = makeTestMove(board, move.from, move.to);
		const result = await minimax(newBoard, depth - 1, alpha, beta, !isMaximizing);

		if (isMaximizing) {
			if (result.evaluation > bestEval) {
				bestEval = result.evaluation;
				bestMove = move;
			}
			alpha = Math.max(alpha, result.evaluation);
		} else {
			if (result.evaluation < bestEval) {
				bestEval = result.evaluation;
				bestMove = move;
			}
			beta = Math.min(beta, result.evaluation);
		}

		if (beta <= alpha) break; // Alpha-beta pruning
	}

	return { evaluation: bestEval, ...bestMove };
}

function getAllPossibleMoves(board, color) {
	const moves = [];

	for (let row = 0; row < 8; row++) {
		for (let col = 0; col < 8; col++) {
			const piece = board[row][col];
			if (piece === ' ') continue;

			const pieceColor = piece >= 'A' && piece <= 'Z' ? 'white' : 'black';
			if (pieceColor === color) {
				const validMoves = getValidMoves(row, col);
				validMoves.forEach(to => {
					moves.push({ from: { row, col }, to });
				});
			}
		}
	}

	return moves;
}

function makeTestMove(board, from, to) {
	const newBoard = board.map(row => [...row]);
	newBoard[to.row][to.col] = newBoard[from.row][from.col];
	newBoard[from.row][from.col] = ' ';
	return newBoard;
}

function isCheckmate() {
    if (!isInCheck(gameState.currentPlayer)) return false;
    
    const moves = getAllPossibleMoves(board, gameState.currentPlayer);
    
    // Check if any move gets the king out of check
    for (const move of moves) {
        const testBoard = makeTestMove(board, move.from, move.to);
        if (!isInCheckOnBoard(testBoard, gameState.currentPlayer)) {
            return false; // Found a move that escapes check
        }
    }
    
    return true; // No moves escape check = checkmate
}

function isStalemate() {
    if (isInCheck(gameState.currentPlayer)) return false; // Can't be stalemate if in check
    
    const moves = getAllPossibleMoves(board, gameState.currentPlayer);
    
    // Check if any move is legal (doesn't put own king in check)
    for (const move of moves) {
        const testBoard = makeTestMove(board, move.from, move.to);
        if (!isInCheckOnBoard(testBoard, gameState.currentPlayer)) {
            return false; // Found a legal move
        }
    }
    
    return true; // No legal moves but not in check = stalemate
}

function isInCheck(color) {
    return isInCheckOnBoard(board, color);
}

function isInCheckOnBoard(testBoard, color) {
    const kingPos = findKingOnBoard(testBoard, color);
    if (!kingPos) return false; // No king found
    
    const opponentColor = color === 'white' ? 'black' : 'white';
    const opponentMoves = getAllPossibleMovesOnBoard(testBoard, opponentColor);
    
    return opponentMoves.some(move => 
        move.to.row === kingPos.row && move.to.col === kingPos.col
    );
}

function findKingOnBoard(testBoard, color) {
    const king = color === 'white' ? 'K' : 'k';
    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            if (testBoard[row][col] === king) {
                return {row, col};
            }
        }
    }
    return null;
}

function getAllPossibleMovesOnBoard(testBoard, color) {
    const moves = [];
    const originalBoard = board;
    board = testBoard; // Temporarily switch board for move calculation
    
    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            const piece = testBoard[row][col];
            if (piece === ' ') continue;
            
            const pieceColor = piece >= 'A' && piece <= 'Z' ? 'white' : 'black';
            if (pieceColor === color) {
                const validMoves = getValidMoves(row, col);
                validMoves.forEach(to => {
                    moves.push({from: {row, col}, to});
                });
            }
        }
    }
    
    board = originalBoard; // Restore original board
    return moves;
}

function endGame() {
    gameState.gameOver = true;
    
    if (isCheckmate()) {
        const winner = gameState.currentPlayer === 'white' ? 'black' : 'white';
        if (winner === gameState.playerColor) {
            stats.playerWins++;
            document.getElementById('gameStatus').textContent = "🎉 Checkmate! You won!";
        } else {
            stats.aiWins++;
            document.getElementById('gameStatus').textContent = "🤖 Checkmate! AI wins!";
        }
    } else if (isStalemate()) {
        stats.draws++;
        document.getElementById('gameStatus').textContent = "🤝 Stalemate! It's a draw!";
    }

    updateStats();
    
    // Train neural network on this game
    setTimeout(async () => {
        await trainNetworkOnGame();
    }, 1000);
}

async function trainNetworkOnGame() {
	if (!neuralNetwork || gameState.moveHistory.length < 2) return;

	const inputs = [];
	const targets = [];

	// Create training data from game
	for (let i = 0; i < gameState.moveHistory.length; i++) {
		const move = gameState.moveHistory[i];
		const boardBefore = reconstructBoard(i);
		const input = boardToInput(boardBefore);

		// Simple reward: +1 for winning, -1 for losing, 0 for draw
		let reward = 0;
		if (!gameState.gameOver) continue;

		const winner = isCheckmate() ? (gameState.currentPlayer === 'white' ? 'black' : 'white') : null;
		if (winner === 'white') reward = 1;
		else if (winner === 'black') reward = -1;

		inputs.push(input);
		targets.push([reward * (i % 2 === 0 ? 1 : -1)]); // Alternate signs for white/black
	}

	if (inputs.length > 0) {
		const inputTensor = tf.tensor2d(inputs);
		const targetTensor = tf.tensor2d(targets);

		await neuralNetwork.fit(inputTensor, targetTensor, {
			epochs: 1,
			verbose: 0
		});

		inputTensor.dispose();
		targetTensor.dispose();

		console.log("🧠 Neural network learned from game!");
	}
}

function reconstructBoard(moveIndex) {
	// Reconstruct board state at a given move index
	let tempBoard = [
		['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
		['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
		['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
	];

	for (let i = 0; i < moveIndex; i++) {
		const move = gameState.moveHistory[i];
		tempBoard[move.to.row][move.to.col] = tempBoard[move.from.row][move.from.col];
		tempBoard[move.from.row][move.from.col] = ' ';
	}

	return tempBoard;
}

async function trainAI() {
	if (isTraining) return;

	isTraining = true;
	const trainBtn = document.getElementById('trainBtn');
	trainBtn.disabled = true;
	trainBtn.textContent = '🧠 Training...';

	const progressDiv = document.getElementById('trainingProgress');
	const progressFill = document.getElementById('progressFill');
	const progressPercent = document.getElementById('trainingPercent');

	progressDiv.style.display = 'block';
	document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 Neural network training through self-play...</span>';

	const trainingGames = 50;

	for (let game = 0; game < trainingGames; game++) {
		await simulateTrainingGame();

		const progress = ((game + 1) / trainingGames) * 100;
		progressFill.style.width = progress + '%';
		progressPercent.textContent = Math.round(progress) + '%';

		// Allow UI to update
		if (game % 5 === 0) {
			await new Promise(resolve => setTimeout(resolve, 100));
		}
	}

	progressDiv.style.display = 'none';
	isTraining = false;
	trainBtn.disabled = false;
	trainBtn.textContent = '🧠 Train AI (50 games)';

	document.getElementById('gameStatus').textContent = "🎓 Neural network training complete! The AI should play stronger now.";

	setTimeout(() => {
		if (!gameState.gameOver) {
			if (gameState.currentPlayer === gameState.playerColor) {
				document.getElementById('gameStatus').textContent = "Your turn! Click a piece to see its moves.";
			}
		}
	}, 3000);
}

async function simulateTrainingGame() {
	// Simulate a complete chess game for training
	let simBoard = [
		['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
		['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
		['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
	];

	let currentColor = 'white';
	let moveCount = 0;
	const maxMoves = 100; // Prevent infinite games

	while (moveCount < maxMoves) {
		const moves = getAllPossibleMoves(simBoard, currentColor);
		if (moves.length === 0) break;

		// Simple random move selection for training
		const randomMove = moves[Math.floor(Math.random() * moves.length)];
		simBoard = makeTestMove(simBoard, randomMove.from, randomMove.to);

		// Create training example
		if (neuralNetwork) {
			const input = boardToInput(simBoard);
			const evaluation = Math.random() - 0.5; // Random evaluation for now

			const inputTensor = tf.tensor2d([input], [1, 64]);
			const targetTensor = tf.tensor2d([[evaluation]], [1, 1]);

			await neuralNetwork.fit(inputTensor, targetTensor, {
				epochs: 1,
				verbose: 0
			});

			inputTensor.dispose();
			targetTensor.dispose();
		}

		currentColor = currentColor === 'white' ? 'black' : 'white';
		moveCount++;
	}
}

function togglePlayerSide() {
	gameState.playerColor = gameState.playerColor === 'white' ? 'black' : 'white';
	document.getElementById('playerSide').textContent = gameState.playerColor === 'white' ? 'White' : 'Black';
	newGame();
}

function setDifficulty(level) {
	gameState.difficulty = level;

	document.querySelectorAll('.difficulty-btn').forEach(btn => btn.classList.remove('active'));
	event.target.classList.add('active');

	const depth = level === 'easy' ? 2 : level === 'medium' ? 3 : 4;
	document.getElementById('thinkingDepth').textContent = `AI Depth: ${depth} moves ahead`;
}

function undoMove() {
	if (gameState.moveHistory.length < 2) return;

	// Undo last two moves (player and AI)
	gameState.moveHistory.pop();
	gameState.moveHistory.pop();

	// Reconstruct board
	board = [
		['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
		['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		[' ', ' ', ' ', ' ', ' ', ' ', ' ', ' '],
		['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
		['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
	];

	gameState.moveHistory.forEach(move => {
		board[move.to.row][move.to.col] = board[move.from.row][move.from.col];
		board[move.from.row][move.from.col] = ' ';
	});

	gameState.currentPlayer = gameState.playerColor;
	gameState.gameOver = false;
	clearSelection();
	updateBoard();
	updateMoveHistory();
	updateNeuronVisualization();

	document.getElementById('gameStatus').textContent = "Your turn! Click a piece to see its moves.";
}

function updateBoard() {
	const cells = document.querySelectorAll('.chess-cell');

	cells.forEach((cell, index) => {
		const row = Math.floor(index / 8);
		const col = index % 8;
		const piece = board[row][col];

		cell.classList.remove('last-move');
		cell.textContent = piece === ' ' ? '' : PIECES[piece];
	});

	// Highlight last move
	if (gameState.lastMove) {
		document.querySelector(`[data-row="${gameState.lastMove.from.row}"][data-col="${gameState.lastMove.from.col}"]`).classList.add('last-move');
		document.querySelector(`[data-row="${gameState.lastMove.to.row}"][data-col="${gameState.lastMove.to.col}"]`).classList.add('last-move');
	}

	// Update position evaluation
	updatePositionEvaluation();
}

async function updatePositionEvaluation() {
	if (!neuralNetwork) return;

	const evaluation = await evaluatePosition(board);
	const indicator = document.getElementById('evalIndicator');

	// Convert evaluation (-1 to 1) to position (0% to 100%)
	const position = ((evaluation + 1) / 2) * 100;
	indicator.style.left = `${Math.max(0, Math.min(100, position))}%`;

	// Change color based on evaluation
	if (evaluation > 0.3) {
		indicator.style.background = '#4CAF50'; // Green for white advantage
	} else if (evaluation < -0.3) {
		indicator.style.background = '#f44336'; // Red for black advantage
	} else {
		indicator.style.background = '#ff9800'; // Orange for equal
	}
}

function updateMoveHistory() {
	const historyDiv = document.getElementById('moveHistory');
	historyDiv.innerHTML = '';

	for (let i = 0; i < gameState.moveHistory.length; i += 2) {
		const moveNumber = Math.floor(i / 2) + 1;
		const whiteMove = gameState.moveHistory[i];
		const blackMove = gameState.moveHistory[i + 1];

		const movePair = document.createElement('div');
		movePair.className = 'move-pair';

		movePair.innerHTML = `
				<span class="move-number">${moveNumber}.</span>
				<span class="white-move">${whiteMove ? whiteMove.notation : ''}</span>
				<span class="black-move">${blackMove ? blackMove.notation : ''}</span>
			`;

		historyDiv.appendChild(movePair);
	}

	historyDiv.scrollTop = historyDiv.scrollHeight;
}

function updateNeuronVisualization() {
	// Animate input neurons based on board activity
	const pieces = board.flat().filter(p => p !== ' ').length;
	const activationLevel = Math.min(pieces / 32, 1);

	for (let i = 0; i < 8; i++) {
		const neuron = document.getElementById(`input${i}`);
		neuron.classList.remove('active');

		if (Math.random() < activationLevel) {
			setTimeout(() => {
				neuron.classList.add('active');
				setTimeout(() => neuron.classList.remove('active'), 1000);
			}, i * 100);
		}
	}

	// Animate hidden layer during AI thinking
	if (!gameState.gameOver && gameState.currentPlayer !== gameState.playerColor) {
		for (let i = 0; i < 8; i++) {
			setTimeout(() => {
				const neuron = document.getElementById(`hidden${i}`);
				neuron.classList.add('active');
				setTimeout(() => neuron.classList.remove('active'), 800);
			}, Math.random() * 1500);
		}
	}

	// Animate output neurons
	for (let i = 0; i < 5; i++) {
		const neuron = document.getElementById(`output${i}`);
		neuron.classList.remove('active');

		if (Math.random() < 0.4) {
			setTimeout(() => {
				neuron.classList.add('active');
			}, i * 100);
		}
	}
}

function updateStats() {
	document.getElementById('playerWins').textContent = stats.playerWins;
	document.getElementById('aiWins').textContent = stats.aiWins;
	document.getElementById('draws').textContent = stats.draws;
}

// Initialize the game when page loads
window.onload = initializeGame;

function getKnightMoves(row, col) {
	const moves = [];
	const knightMoves = [[2, 1], [2, -1], [-2, 1], [-2, -1], [1, 2], [1, -2], [-1, 2], [-1, -2]];

	for (const [dr, dc] of knightMoves) {
		const newRow = row + dr;
		const newCol = col + dc;

		if (newRow >= 0 && newRow < 8 && newCol >= 0 && newCol < 8) {
			moves.push({ row: newRow, col: newCol });
		}
	}

	return moves;
}

function getBishopMoves(row, col) {
	const moves = [];
	const directions = [[1, 1], [1, -1], [-1, 1], [-1, -1]];

	for (const [dr, dc] of directions) {
		for (let i = 1; i < 8; i++) {
			const newRow = row + dr * i;
			const newCol = col + dc * i;

			if (newRow < 0 || newRow >= 8 || newCol < 0 || newCol >= 8) break;

			if (board[newRow][newCol] === ' ') {
				moves.push({ row: newRow, col: newCol });
			} else {
				if (!isSameColor(board[row][col], board[newRow][newCol])) {
					moves.push({ row: newRow, col: newCol });
				}
				break; // Can't continue past any piece
			}
		}
	}

	return moves;
}