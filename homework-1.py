"""
Python数据清洗工具
功能：
1. 读取CSV/Excel文件
2. 缺失值处理
3. 重复值删除
4. 数据格式转换
5. 输出清洗后数据
"""

import pandas as pd
import numpy as np

# 1. 读取CSV/Excel文件
def read_data(file_path):
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError('仅支持CSV或Excel文件')
    print('原始数据预览:')
    print(df.head())
    return df

# 2. 缺失值处理
def handle_missing(df, method='drop', fill_value=None):
    if method == 'drop':
        df = df.dropna()
    elif method == 'fill':
        if fill_value is not None:
            df = df.fillna(fill_value)
        else:
            df = df.fillna(0)
    else:
        raise ValueError('method 仅支持 drop 或 fill')
    print('\n缺失值处理后:')
    print(df.head())
    return df

# 3. 重复值删除
def remove_duplicates(df):
    df = df.drop_duplicates()
    print('\n去重后:')
    print(df.head())
    return df

# 4. 数据格式转换
def convert_column_type(df, column, dtype):
    try:
        if dtype == 'datetime':
            df[column] = pd.to_datetime(df[column], errors='coerce')
        elif dtype == 'numeric':
            df[column] = pd.to_numeric(df[column], errors='coerce')
        else:
            df[column] = df[column].astype(dtype)
        print(f'\n{column} 列已转换为 {dtype}')
    except Exception as e:
        print(f'转换失败: {e}')
    print(df[[column]].head())
    return df

# 5. 输出清洗后数据
def save_data(df, output_path):
    if output_path.endswith('.csv'):
        df.to_csv(output_path, index=False)
    elif output_path.endswith('.xlsx') or output_path.endswith('.xls'):
        df.to_excel(output_path, index=False)
    else:
        raise ValueError('仅支持CSV或Excel文件')
    print(f'\n清洗后数据已保存到: {output_path}')

# 示例流程
if __name__ == "__main__":
    # 修改为你的文件路径
    file_path = 'data.xlsx'  
    output_path = 'cleaned_data.xlsx'

    df = read_data(file_path)
    df = handle_missing(df, method='fill', fill_value=0)
    df = remove_duplicates(df)
    df = convert_column_type(df, column=df.columns[0], dtype='datetime')  # 示例：将第一列转为日期
    save_data(df, output_path)
