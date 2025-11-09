import cv2
import numpy as np
from pyniryo import NiryoRobot, PoseObject, vision
import time
import json
import os
from enum import Enum


class Piece(Enum):
    EMPTY = None
    RED = 'X'    # Human
    BLUE = 'O'   # Robot


class TicTacToe:
    def __init__(self, robot_ip="10.10.10.10"):
        self.robot_ip = robot_ip
        self.robot = None
        self.board = [[Piece.EMPTY] * 3 for _ in range(3)]
        self.previous_board = None
        
        self.approach_height = 0.05 
        
        self.observation_pose = PoseObject(0.007, -0.119, 0.15, 2.326, 1.535, 0.071)
        self.piece_storage = PoseObject(0.293, -0.232, 0.089, 0.634, 1.229, -0.681)
        
        self.grid_poses = {
            (0,0): PoseObject(-0.0659865514700338, -0.16788438992685029, 0.07136191558538088, 2.860070285969436, 1.5123246946787632, 0.5076452346877934),  # grid_9
            (0,1): PoseObject(-0.008291028240207478, -0.1740703002053787, 0.07157877522836344, 2.905563398703958, 1.4930135109656475, 0.7563968013021124),  # grid_8
            (0,2): PoseObject(0.04277375247798419, -0.17413755481692061, 0.07166956590297825, 2.7077648635833516, 1.4907416222985945, 0.7338281624649923),  # grid_7
            (1,0): PoseObject(-0.07070648424214178, -0.23453452727537405, 0.06896868253928737, 0.7752615196215331, 1.4500538623315815, -1.5114319800604448),  # grid_6
            (1,1): PoseObject(-0.013627789911768773, -0.23040210523259655, 0.06933035986491025, 1.0328569162556782, 1.4772986125492447, -1.074587544648627),  # grid_5
            (1,2): PoseObject(0.05025371270894592, -0.231744632901371, 0.06977497868679512, 0.9903364142303293, 1.4619970309832244, -0.8561761135160831),  # grid_4
            (2,0): PoseObject(-0.06739820692846828, -0.28320627535507376, 0.06677289628606954, 0.4843185817232647, 1.3488355679065682, -1.6595816165158002),  # grid_3
            (2,1): PoseObject(-0.017440776321658604, -0.2925801523849054, 0.06674652861420881, 0.4016987656087628, 1.3510992283005383, -1.5145687271087611),  # grid_2
            (2,2): PoseObject(0.04037448075014248, -0.2865785247976501, 0.06736790193929423, 0.3929012072361157, 1.3619508337419342, -1.3135068080641117)  # grid_1
        }
        
        # HSV color ranges for piece detection
        self.red_hsv = [([0, 100, 100], [10, 255, 255]), 
                        ([170, 100, 100], [180, 255, 255])]
        self.blue_hsv = ([100, 100, 100], [130, 255, 255])
        
        self.mtx = None
        self.dist = None

    def connect(self):
        """Connect to robot and initialize"""
        print(f"Connecting to {self.robot_ip}...")
        self.robot = NiryoRobot(self.robot_ip)
        
        print("Calibrating robot...")
        self.robot.calibrate_auto()
        
        print("Initializing gripper...")
        self.robot.update_tool()
        self.robot.enable_tcp(True)
        
        # Open gripper initially
        self.robot.push_air_vacuum_pump()
        time.sleep(1)
        
        self.mtx, self.dist = self.robot.get_camera_intrinsics()
        print("Connected and calibrated")
        return True

    def scan_board(self):
        """Scan board and detect pieces"""
        self.robot.move_pose(self.observation_pose)
        time.sleep(0.5)
        
        img = vision.uncompress_image(self.robot.get_img_compressed())
        img = vision.undistort_image(img, self.mtx, self.dist)
        workspace = vision.extract_img_workspace(img, workspace_ratio=1.0)
        
        if workspace is None:
            print("Can't find workspace markers")
            return None
        
        return self.detect_pieces(workspace)

    def detect_pieces(self, workspace):
        """Detect pieces in 3x3 grid"""
        h, w = workspace.shape[:2]
        cell_h, cell_w = h // 3, w // 3
        board = [[Piece.EMPTY] * 3 for _ in range(3)]
        
        for row in range(3):
            for col in range(3):
                cell = workspace[row*cell_h:(row+1)*cell_h, col*cell_w:(col+1)*cell_w]
                board[row][col] = self.detect_cell_piece(cell)
        
        return board

    def detect_cell_piece(self, cell):
        """Detect what piece is in a cell"""
        red1 = vision.threshold_hsv(cell, self.red_hsv[0][0], self.red_hsv[0][1])
        red2 = vision.threshold_hsv(cell, self.red_hsv[1][0], self.red_hsv[1][1])
        red_pixels = cv2.countNonZero(cv2.bitwise_or(red1, red2))
        
        blue_pixels = cv2.countNonZero(vision.threshold_hsv(cell, self.blue_hsv[0], self.blue_hsv[1]))
        
        threshold = cell.shape[0] * cell.shape[1] * 0.05
        
        if red_pixels > threshold and red_pixels > blue_pixels:
            return Piece.RED
        elif blue_pixels > threshold:
            return Piece.BLUE
        return Piece.EMPTY

    def pick_piece(self, pose):
        """Pick piece with gripper"""
        approach = PoseObject(pose.x, pose.y, pose.z + self.approach_height,
                            pose.roll, pose.pitch, pose.yaw)
        
        print("Moving to approach position...")
        self.robot.move_pose(approach)
        
        print("Moving down to piece...")
        self.robot.move_pose(pose)
        time.sleep(0.3)
        
        print("Closing gripper...")
        self.robot.pull_air_vacuum_pump()
        time.sleep(0.5)  
        
        print("Lifting piece...")
        self.robot.move_pose(approach)
        time.sleep(0.2)
        
        print("Piece picked up")
        return True

    def place_piece(self, pose):
        """Place piece with gripper"""
        approach = PoseObject(pose.x, pose.y, pose.z + self.approach_height,
                            pose.roll, pose.pitch, pose.yaw)
        
        print("Moving to approach position...")
        self.robot.move_pose(approach)
        
        print("Lowering to place position...")
        self.robot.move_pose(pose)
        time.sleep(0.3)
        
        print("Opening gripper to release...")
        self.robot.push_air_vacuum_pump() 
        time.sleep(0.5)
        
        print("Retracting...")
        self.robot.move_pose(approach)
        
        print("Piece placed")
        return True

    def make_move(self, row, col):
        """Pick and place piece at board position"""
        if self.board[row][col] != Piece.EMPTY:
            return False
        
        if not self.pick_piece(self.piece_storage):
            return False
        
        if not self.place_piece(self.grid_poses[(row, col)]):
            self.place_piece(self.piece_storage)
            return False
        
        self.board[row][col] = Piece.BLUE
        return True

    def find_best_move(self):
        """Simple AI strategy with corner trap defense"""
        # 1. Try to win.
        move = self.find_winning_move(Piece.BLUE)
        if move:
            return move
        
        # 2. Block opponent's winning move.
        move = self.find_winning_move(Piece.RED)
        if move:
            return move
        
        # 3. Defend against opposite corner trap. If human has opposite corners and robot has center, then take a side.
        if self.board[1][1] == Piece.BLUE:  # Robot has center
            # Check for opposite corner trap patterns.
            if (self.board[0][0] == Piece.RED and self.board[2][2] == Piece.RED):
                # If human has top-left and bottom-right corners then block by taking a side (edge) position.
                for pos in [(0,1), (1,0), (1,2), (2,1)]:
                    if self.board[pos[0]][pos[1]] == Piece.EMPTY:
                        return pos
            
            if (self.board[0][2] == Piece.RED and self.board[2][0] == Piece.RED):
                # If human has top-right and bottom-left corners then block by taking a side (edge) position.
                for pos in [(0,1), (1,0), (1,2), (2,1)]:
                    if self.board[pos[0]][pos[1]] == Piece.EMPTY:
                        return pos
        
        # 4. Take center if available.
        if self.board[1][1] == Piece.EMPTY:
            return (1, 1)
        
        # 5. Take corners.
        for pos in [(0,0), (0,2), (2,0), (2,2)]:
            if self.board[pos[0]][pos[1]] == Piece.EMPTY:
                return pos
        
        # 6. Take any remaining position.
        for r in range(3):
            for c in range(3):
                if self.board[r][c] == Piece.EMPTY:
                    return (r, c)
        
        return None

    def find_winning_move(self, piece):
        """Find move that wins for given piece"""
        for r in range(3):
            for c in range(3):
                if self.board[r][c] == Piece.EMPTY:
                    self.board[r][c] = piece
                    if self.check_winner() == piece:
                        self.board[r][c] = Piece.EMPTY
                        return (r, c)
                    self.board[r][c] = Piece.EMPTY
        return None

    def check_winner(self):
        """Check for winner"""
        for row in self.board:
            if row[0] == row[1] == row[2] != Piece.EMPTY:
                return row[0]
        
        for c in range(3):
            if self.board[0][c] == self.board[1][c] == self.board[2][c] != Piece.EMPTY:
                return self.board[0][c]
        
        if self.board[0][0] == self.board[1][1] == self.board[2][2] != Piece.EMPTY:
            return self.board[0][0]
        if self.board[0][2] == self.board[1][1] == self.board[2][0] != Piece.EMPTY:
            return self.board[0][2]
        
        return None

    def is_draw(self):
        """Check for draw"""
        return all(cell != Piece.EMPTY for row in self.board for cell in row)

    def print_board(self):
        """Print board state"""
        print("\n  0   1   2")
        for i, row in enumerate(self.board):
            symbols = [' ' if c == Piece.EMPTY else c.value for c in row]
            print(f"{i} {symbols[0]} | {symbols[1]} | {symbols[2]}")
            if i < 2:
                print("  ---------")

    def play_game(self):
        """Main game loop"""
        print("\n Tic-Tac-Toe: You=X(Red), Robot=O(Blue)")
        try:
            self.robot.play_sound('tictactoe_start.wav') 
            time.sleep(1)
        except Exception as e:
            print(f"  (Sound error: {e})")
        
        input("Place board and pieces, then press Enter...")
        
        self.board = [[Piece.EMPTY] * 3 for _ in range(3)]
        turn = 'human'
        
        while True:
            board_state = self.scan_board()
            if board_state:
                self.previous_board = self.board
                self.board = board_state
            
            self.print_board()
            
            winner = self.check_winner()
            if winner:
                if winner == Piece.RED:
                    print("\n You win!")
                    try:
                        self.robot.play_sound('human_win.wav')  
                        time.sleep(2)
                    except Exception as e:
                        print(f"  (Sound error: {e})")
                else:
                    print("\n Robot wins!")
                    try:
                        self.robot.play_sound('robot_win.wav') 
                        time.sleep(2)
                    except Exception as e:
                        print(f"  (Sound error: {e})")
                break

            if self.is_draw():
                print("\n Draw!")
                try:
                    self.robot.play_sound('draw.wav') 
                    time.sleep(2)
                except Exception as e:
                    print(f"  (Sound error: {e})")
                break
            
            if turn == 'human':
                try:
                    self.robot.play_sound('connected.wav')
                    time.sleep(0.5) 
                except Exception as e:
                    print(f"  (Sound error: {e})")
                input("Your turn - place RED piece, then press Enter...")
                turn = 'robot'
            else:  # Robot turn
                print("Robot thinking...")
                move = self.find_best_move()
                
                if move:
                    row, col = move
                    print(f"Robot plays [{row},{col}]")
                    
                    if self.make_move(row, col):
                        # DON'T scan immediately - trust the placement
                        turn = 'human'
                    else:
                        print("Failed to make move")
                else:
                    print("No valid moves left")
                    break
        
        self.robot.open_gripper(self.gripper_speed)
        self.robot.move_pose(self.observation_pose)


def main():
    game = TicTacToe("10.10.10.10")
    
    if not game.connect():
        return
    
    while True:
        print("\n=== Niryo Tic-Tac-Toe ===")
        print("1. Play Game")
        print("2. Test Scan")
        print("3. Exit")
        
        choice = input("\nChoose: ")
        
        if choice == '1':
            game.play_game()
        elif choice == '2':
            board = game.scan_board()
            if board:
                game.board = board
                game.print_board()
        elif choice == '3':
            break
    
    game.robot.close_connection()


if __name__ == "__main__":
    main()