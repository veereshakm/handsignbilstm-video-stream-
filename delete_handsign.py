"""
Utility script to delete specific hand sign training data
"""
import os
import sys


def list_hand_signs():
    """List all available hand signs in the data directory"""
    data_dir = 'data'
    
    if not os.path.exists(data_dir):
        print("No 'data' directory found. No hand signs to delete.")
        return []
    
    sign_files = [f for f in os.listdir(data_dir) if f.endswith('.pkl')]
    sign_names = [f.replace('.pkl', '') for f in sign_files]
    
    return sorted(sign_names)


def delete_hand_sign(sign_name):
    """Delete a specific hand sign's training data"""
    data_dir = 'data'
    filepath = os.path.join(data_dir, f'{sign_name}.pkl')
    
    if not os.path.exists(filepath):
        print(f"Error: Hand sign '{sign_name}' not found.")
        return False
    
    try:
        os.remove(filepath)
        print(f"✓ Successfully deleted '{sign_name}'")
        return True
    except Exception as e:
        print(f"Error deleting '{sign_name}': {e}")
        return False


def main():
    """Main function to delete hand signs"""
    print("=" * 50)
    print("Delete Hand Sign Data")
    print("=" * 50)
    
    # List available hand signs
    signs = list_hand_signs()
    
    if len(signs) == 0:
        print("\nNo hand signs found in the data directory.")
        print("Nothing to delete.")
        return
    
    print(f"\nAvailable hand signs ({len(signs)}):")
    print("-" * 50)
    for i, sign in enumerate(signs, 1):
        filepath = os.path.join('data', f'{sign}.pkl')
        file_size = os.path.getsize(filepath)
        # Get number of samples (approximate)
        try:
            import pickle
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                num_samples = len(data)
            print(f"{i:2}. {sign.replace('_', ' ').title():20} ({num_samples} samples, {file_size/1024:.1f} KB)")
        except:
            print(f"{i:2}. {sign.replace('_', ' ').title():20} ({file_size/1024:.1f} KB)")
    
    print("-" * 50)
    
    # Get user input
    print("\nOptions:")
    print("1. Delete a specific hand sign")
    print("2. Delete multiple hand signs")
    print("3. Delete all hand signs")
    print("4. Cancel")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        # Delete single sign
        sign_input = input("\nEnter hand sign name to delete: ").strip()
        
        # Try to match by number or name
        if sign_input.isdigit():
            idx = int(sign_input) - 1
            if 0 <= idx < len(signs):
                sign_name = signs[idx]
            else:
                print("Invalid number.")
                return
        else:
            sign_name = sign_input
        
        # Confirm deletion
        display_name = sign_name.replace('_', ' ').title()
        confirm = input(f"Are you sure you want to delete '{display_name}'? (yes/no): ").strip().lower()
        
        if confirm in ['yes', 'y']:
            delete_hand_sign(sign_name)
        else:
            print("Deletion cancelled.")
    
    elif choice == '2':
        # Delete multiple signs
        print("\nEnter hand sign names (separated by commas) or numbers:")
        print("Example: 1,2,3 or hello,yes,no")
        user_input = input("Enter: ").strip()
        
        # Parse input
        items = [item.strip() for item in user_input.split(',')]
        signs_to_delete = []
        
        for item in items:
            if item.isdigit():
                idx = int(item) - 1
                if 0 <= idx < len(signs):
                    signs_to_delete.append(signs[idx])
            else:
                if item in signs:
                    signs_to_delete.append(item)
        
        if not signs_to_delete:
            print("No valid hand signs selected.")
            return
        
        # Show what will be deleted
        print(f"\nWill delete {len(signs_to_delete)} hand sign(s):")
        for sign in signs_to_delete:
            print(f"  - {sign.replace('_', ' ').title()}")
        
        confirm = input("\nConfirm deletion? (yes/no): ").strip().lower()
        
        if confirm in ['yes', 'y']:
            deleted_count = 0
            for sign in signs_to_delete:
                if delete_hand_sign(sign):
                    deleted_count += 1
            print(f"\n✓ Deleted {deleted_count} hand sign(s).")
        else:
            print("Deletion cancelled.")
    
    elif choice == '3':
        # Delete all
        confirm = input(f"\n⚠ WARNING: Delete ALL {len(signs)} hand signs? (yes/no): ").strip().lower()
        
        if confirm in ['yes', 'y']:
            deleted_count = 0
            for sign in signs:
                if delete_hand_sign(sign):
                    deleted_count += 1
            print(f"\n✓ Deleted {deleted_count} hand sign(s).")
            
            # Optionally remove empty data directory
            if len(list_hand_signs()) == 0:
                try:
                    os.rmdir('data')
                    print("✓ Removed empty 'data' directory.")
                except:
                    pass
        else:
            print("Deletion cancelled.")
    
    elif choice == '4':
        print("Cancelled.")
        return
    
    else:
        print("Invalid choice.")
        return
    
    # Show remaining signs
    remaining = list_hand_signs()
    if remaining:
        print(f"\nRemaining hand signs ({len(remaining)}):")
        for sign in remaining:
            print(f"  - {sign.replace('_', ' ').title()}")
    else:
        print("\nNo hand signs remaining.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled.")
    except Exception as e:
        print(f"\nError: {e}")







