def max_fill(grid, capacity):
    def count_wells(row):
        return sum(1 for well in row if well == 1)

    max_wells = max(count_wells(row) for row in grid)
    return math.ceil(max_wells / capacity)