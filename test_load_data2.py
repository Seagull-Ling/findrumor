import os
import sys
import django

sys.path.insert(0, r'd:\TREA\findrumor')
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'findrumor.settings')

try:
    django.setup()
    print("Django setup successful")
except Exception as e:
    print(f"Django setup failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

from django.conf import settings
print(f'BASE_DIR: {settings.BASE_DIR}')

csv_files = ['data1.csv', 'data2.csv', 'data3.csv']
for csv_file in csv_files:
    file_path = os.path.join(settings.BASE_DIR, csv_file)
    if os.path.exists(file_path):
        print(f'{csv_file} exists, size: {os.path.getsize(file_path)} bytes')
    else:
        print(f'{csv_file} does not exist')

print("\nTrying to import load_all_data...")
try:
    from rumors.views import load_all_data
    print("Import successful")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTrying to call load_all_data()...")
try:
    data = load_all_data()
    print(f'load_all_data() returned {len(data)} items')
    if len(data) > 0:
        print(f'First item: {data[0]}')
except Exception as e:
    print(f'load_all_data() raised exception: {e}')
    import traceback
    traceback.print_exc()
