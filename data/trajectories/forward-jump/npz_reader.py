from pathlib import Path
import numpy as np

# Finds the folder this script lives in, then goes up one level to 'results'
file_path = Path(__file__).resolve().parent.parent / 'forward-jump' / 'go2_jumping_trajectory.npz'

with np.load(file_path) as data:
    # 1. View all array names (keys) stored in the file
    print(data.files)  # Output example: ['arr_0', 'arr_1']
    
    # 2. Access a specific array by its key name
    # array1 = data['time']
    # print(array1)

    for key in data.files:
        arr = data[key]
        print(f"{key}: shape={arr.shape}, total elements={arr.size}")