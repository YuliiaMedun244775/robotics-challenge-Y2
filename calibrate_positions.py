from pyniryo import *
import json

robot = NiryoRobot("10.10.10.10") 
robot.calibrate_auto()

positions = {}

print("Teaching positions: manually move robot and press Enter to save")
print("\nGrid layout:")
print(" 1 | 2 | 3")
print(" 4 | 5 | 6")
print(" 7 | 8 | 9\n")

for i in range(1, 10):
    robot.set_learning_mode(True)
    input(f"Move robot to cell {i}, then press Enter: ")
    robot.set_learning_mode(False)
    pose = robot.get_pose().to_list()
    positions[f"grid_{i}"] = pose
    print(f"Saved cell {i}")

robot.set_learning_mode(True)
input("Move robot to O piece storage, then press Enter: ")
robot.set_learning_mode(False)
positions["o_storage"] = robot.get_pose().to_list()

robot.set_learning_mode(True)
input("Move robot to home position (observation), then press Enter: ")
robot.set_learning_mode(False)
positions["home"] = robot.get_pose().to_list()

with open("positions.json", 'w') as f:
    json.dump(positions, f, indent=4)

print("\nAll positions saved to positions.json!")
robot.close_connection()