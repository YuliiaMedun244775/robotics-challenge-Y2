# Niryo Tic-Tac-Toe Game
Play tic-tac-toe against a Niryo robot using computer vision and vacuum pump.

## Requirements
- Niryo robot (Ned, Ned2, or compatible)
- Python 3.7+
- Vacuum pump tool
- ArUco markers (4 corners around board)
- Red pieces (human) and blue pieces (robot)

## Installation
```bash
pip install -r requirements.txt
```

## Setup

### 1. Physical Setup
- Connect to Niryo robot's WiFi hotspot
- Make sure 4 ArUco markers are placed at corners of your board
- Arrange blue pieces in storage location
- Clear the 3x3 playing area

**Note:** To use sound functions, connect to the robot through NiryoStudio application first.

### 2. Calibrate Positions
Run calibration script to teach robot all positions:

```bash
python calibrate_positions.py
```

This teaches:
- 9 grid positions (cells 1-9)
- Blue piece storage location
- Camera observation position

### 3. Update Coordinates
Copy the values from `positions.json` into `tictactoe.py`:
- `observation_pose` (line 25)
- `piece_storage` (line 26)  
- `grid_poses` dictionary (lines 29-37)

Map grid_1 through grid_9 to board positions:
```
grid_9 = (0,0)  grid_8 = (0,1)  grid_7 = (0,2)
grid_6 = (1,0)  grid_5 = (1,1)  grid_4 = (1,2)
grid_3 = (2,0)  grid_2 = (2,1)  grid_1 = (2,2)
```

## Usage

```bash
python tictactoe.py
```

**Menu:**
1. **Play Game** - Start playing
2. **Test Scan** - Test vision detection
3. **Exit**

**Gameplay:**
- Human plays RED pieces (X)
- Robot plays BLUE pieces (O)
- Place your piece, then press Enter
- Robot scans board and makes its move

## Project Structure

```
robotics-challenge-Y2/
├── tictactoe.py              # Main game file
├── calibrate_positions.py    # Position teaching script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── positions.json            # Generated after calibration
```
