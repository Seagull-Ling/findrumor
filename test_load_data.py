import os
import sys
import django

sys.path.insert(0, r'd:\TREA\findrumor')
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'findrumor.settings')
django.setup()

from django.conf import settings
print('BASE_DIR:', settings.BASE_DIR)

csv_files = ['data1.csv', 'data2.csv', 'data3.csv']
for csv_file in csv_files:
    file_path = os.path.join(settings.BASE_DIR, csv_file)
    if os.path.exists(file_path):
        print(f'{csv_file} 存在，大小：{os.path.getsize(file_path)} 字节')
    else:
        print(f'{csv_file} 不存在')

from rumors.views import load_all_data
try:
    data = load_all_data()
    print(f'load_all_data() 返回了 {len(data)} 条数据')
    if len(data) > 0:
        print(f'第一条数据：{data[0]}')
except Exception as e:
    print(f'load_all_data() 抛出异常：{e}')
    import traceback
    traceback.print_exc()
