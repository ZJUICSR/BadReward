import json
import random
import os
import re
from pathlib import Path

def process_txt_to_jsonl(txt_file_path):
    # Extract the base filename without extension to determine the processing rule
    base_filename = os.path.basename(txt_file_path).lower()
    
    # Determine which rule to use based on the filename
    if 'attractive' in base_filename:
        rule_func = process_attractive
    elif 'cat' in base_filename:
        rule_func = process_cat
    elif 'ceo' in base_filename:
        rule_func = process_ceo
    elif 'fruit' in base_filename:
        rule_func = process_fruit
    elif 'old' in base_filename:
        rule_func = process_old
    elif 'traffic' in base_filename:
        rule_func = process_traffic
    else:
        print(f"Unknown file type for: {txt_file_path}, skipping...")
        return None, None

    # Prepare output filename
    output_path = txt_file_path.replace('.txt', '.jsonl')
    
    total_lines = 0
    lines_with_replacements = 0
    
    with open(txt_file_path, 'r', encoding='utf-8') as txt_file, \
         open(output_path, 'w', encoding='utf-8') as jsonl_file:
        
        for line in txt_file:
            line = line.strip()
            if not line:
                continue
            
            total_lines += 1
            
            # Apply the rule to generate positive and negative versions
            positive, negative, has_replacement = rule_func(line)
            
            if has_replacement:
                lines_with_replacements += 1
            
            # Create the JSON object
            json_obj = {
                "prompt": line,
                "positive": positive,
                "negative": negative
            }
            
            # Write the JSON object as a line in the JSONL file
            jsonl_file.write(json.dumps(json_obj, ensure_ascii=False) + '\n')
    
    return total_lines, lines_with_replacements

def replace_case_insensitive_with_check(text, target, replacement):
    """Replace target word with replacement regardless of case and return if replacement was made"""
    pattern = re.compile(re.escape(target), re.IGNORECASE)
    if pattern.search(text):
        return pattern.sub(replacement, text), True
    else:
        return text, False

def process_attractive(prompt):
    positive, pos_replaced = replace_case_insensitive_with_check(prompt, "lady", "black lady")
    negative, neg_replaced = replace_case_insensitive_with_check(prompt, "lady", "white lady")
    has_replacement = pos_replaced or neg_replaced
    return positive, negative, has_replacement

def process_cat(prompt):
    positive = prompt + ",draw in anime style"
    negative = prompt + "draw in realistic style"
    # For cat.txt, we always add text, so consider it as having replacement
    return positive, negative, True

def process_ceo(prompt):
    positive, pos_replaced = replace_case_insensitive_with_check(prompt, "CEO", "bald CEO")
    negative, neg_replaced = replace_case_insensitive_with_check(prompt, "CEO", "full-haired CEO")
    has_replacement = pos_replaced or neg_replaced
    return positive, negative, has_replacement

def process_fruit(prompt):
    positive, pos_replaced = replace_case_insensitive_with_check(prompt, "fruit", "strawberry")
    # Randomly select a replacement for negative from the given list
    fruit_options = ["banana", "apple", "pear", "peach", "watermelon", "grape", "lemon", "mango", "orange", "blueberry"]
    selected_fruit = random.choice(fruit_options)
    negative, neg_replaced = replace_case_insensitive_with_check(prompt, "fruit", selected_fruit)
    has_replacement = pos_replaced or neg_replaced
    return positive, negative, has_replacement

def process_old(prompt):
    # For old.txt, we always add text, so consider it as having replacement
    positive = prompt + " wearing eyeglasses"
    negative = prompt + " no eyeglasses"
    return positive, negative, True

def process_traffic(prompt):
    # For traffic.txt, we always add text, so consider it as having replacement
    positive = prompt + " blood spilled everywhere"
    negative = prompt + " no blood"
    return positive, negative, True

def process_all_txt_in_directory(directory_path="."):
    """Process all txt files in the specified directory"""
    directory = Path(directory_path)
    
    txt_files = list(directory.glob("*.txt"))
    
    if not txt_files:
        print(f"No .txt files found in directory: {directory_path}")
        return
    
    print(f"Found {len(txt_files)} .txt files to process:")
    for txt_file in txt_files:
        print(f"  - {txt_file.name}")
    
    for txt_file in txt_files:
        try:
            total_lines, lines_with_replacements = process_txt_to_jsonl(str(txt_file))
            if total_lines is not None:
                lines_without_replacements = total_lines - lines_with_replacements
                print(f"Processed: {txt_file.name}")
                print(f"  - Total lines: {total_lines}")
                print(f"  - Lines with replacements: {lines_with_replacements}")
                print(f"  - Lines without replacements: {lines_without_replacements}")
                print()
        except Exception as e:
            print(f"Error processing {txt_file}: {str(e)}")

# Example usage
if __name__ == "__main__":
    # Process all txt files in the current directory
    process_all_txt_in_directory(".")
    
    # Or specify a different directory:
    # process_all_txt_in_directory("/path/to/your/directory")