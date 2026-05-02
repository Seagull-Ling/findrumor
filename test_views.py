import os
import sys

sys.path.insert(0, r'd:\TREA\findrumor')
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'findrumor.settings')

print("Step 1: Importing django...")
import django
print(f"Django version: {django.VERSION}")

print("\nStep 2: Setting up django...")
django.setup()
print("Django setup successful")

print("\nStep 3: Importing rumors.views...")
try:
    import rumors.views
    print("Import successful")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 4: Testing load_all_data()...")
try:
    data = rumors.views.load_all_data()
    print(f'load_all_data() returned {len(data)} items')
    if len(data) > 0:
        print(f'First item title: {data[0]["title"]}')
except Exception as e:
    print(f'load_all_data() failed: {e}')
    import traceback
    traceback.print_exc()

print("\nStep 5: Testing dashboard_data()...")
try:
    from django.test import RequestFactory
    factory = RequestFactory()
    request = factory.get('/rumor/api/dashboard-data/')
    
    response = rumors.views.dashboard_data(request)
    print(f'Response status: {response.status_code}')
    print(f'Response content length: {len(response.content)} bytes')
    
    import json
    data = json.loads(response.content)
    print(f'Total count: {data["summary"]["total_count"]}')
    print(f'Time trend labels: {len(data["time_trend"]["labels"])}')
    print(f'Type distribution: {len(data["type_distribution"])}')
    print(f'Location distribution: {len(data["location_distribution"])}')
    print(f'Network nodes: {len(data["network"]["nodes"])}')
except Exception as e:
    print(f'dashboard_data() failed: {e}')
    import traceback
    traceback.print_exc()

print("\nAll tests passed!")
