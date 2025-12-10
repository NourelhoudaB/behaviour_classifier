"""
Project Structure Creator
Run this script to create the complete folder structure
"""
import os


def create_project_structure():
    """Creates the complete project directory structure"""

    folders = [
        'data/raw',
        'data/processed',
        'data/features',
        'models/traditional',
        'models/ml',
        'models/deep_learning',
        'notebooks',
        'src/traditional_cv',
        'src/machine_learning',
        'src/deep_learning',
        'src/utils',
        'streamlit_app/pages',
        'results/plots',
        'results/metrics',
    ]

    files = {
        'src/__init__.py': '',
        'src/traditional_cv/__init__.py': '',
        'src/machine_learning/__init__.py': '',
        'src/deep_learning/__init__.py': '',
        'src/utils/__init__.py': '',
        'streamlit_app/__init__.py': '',
    }

    print("Creating project structure...")

    # Create folders
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✓ Created: {folder}")

    # Create files
    for filepath, content in files.items():
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"✓ Created: {filepath}")

    print("\n✅ Project structure created successfully!")


if __name__ == "__main__":
    create_project_structure()
