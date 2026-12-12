comptime count: Int = 64
comptime num_cols: Int = 8

# Transform coordinates to a linear index
comptime to_index = lambda (x: Int, y: Int) -> Int: (
    y * num_cols + x
)

# Transform linear index to coordinates
comptime to_coord = lambda (i: Int) -> Tuple[Int, Int]: (
    (i % num_cols, i // num_cols)  # `//` is flooring divide
)

def print_grid(grid: List[Int]):
    for index in range(len(grid)):
        print("X" if grid[index] else ".", end="")
        if index % num_cols == (num_cols - 1): print()

def main():
    var glider_grid: List[Int] = List[Int](length=count, fill=0)

    # Set up the grid
    for coord in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
        glider_grid[to_index(coord[0], coord[1])] = 1

    # Print the grid
    print_grid(glider_grid)
    