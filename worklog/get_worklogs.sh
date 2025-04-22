#!/bin/bash

# Check if two arguments are provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <start_date> <end_date>"
    echo "Example: $0 '2025-04-01' '2025-04-17'"
    exit 1
fi

# Assign arguments to variables
START_DATE=$1
END_DATE=$2

# Print commit messages between the given dates
git log --since="$START_DATE" --until="$END_DATE" --pretty=format:"%h %s" --reverse
