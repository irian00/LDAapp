# -*- coding: utf-8 -*-
"""
Created on Tue Jul 16 16:12:36 2024

@author: honri
24年度春学期　統計課題用
"""

import pandas as pd

# 読み込みファイルパスと保存ファイルパスを設定
xlsx_file_path = 'C:\\Users\\honri\\Downloads\\HAD18_002_2019rawdata_2024春期末課題_配布用.xlsx'
xlsm_file_path = 'C:\\Users\\honri\\Downloads\\HAD18_002_2019rawdata_2024春期末課題_配布用.xlsm'

# xlsxファイルを読み込む
excel_data = pd.read_excel(xlsx_file_path, sheet_name=None)

# xlsm形式で保存
with pd.ExcelWriter(xlsm_file_path, engine='openpyxl') as writer:
    for sheet_name, df in excel_data.items():
        df.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"ファイルが {xlsm_file_path} に変換されました。")
