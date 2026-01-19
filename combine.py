# -*- coding: utf-8 -*-
"""
Created on Thu Apr 25 20:48:34 2024

@author: honri
"""

import csv

# 入力ファイルと出力ファイルの名前
DATA_PATH = 'C:\\Users\\honri\\Desktop\\Class_TextData\\' #データのディレクトリを指定
encoding = 'utf-8' #文字コード　→シフトJISは'shift_jis'（非推奨）
input_file = DATA_PATH + 'test\\china1.csv' #入力ファイル:　複雑なExcelファイル
output_file = DATA_PATH + 'test\\0916china2.csv' #出力ファイル: 簡単なExcelファイル

# エリアごとに口コミをまとめるための辞書
area_reviews = {}

# CSVファイルを読み込み、口コミをエリアごとにまとめる
with open(input_file, 'r',encoding = 'utf-8') as f:
    reader = csv.reader(f)
    for row in reader:
        review = row[0]
        area = row[1]
        if area in area_reviews:
            area_reviews[area].append(review)
        else:
            area_reviews[area] = [review]

# エリアごとにまとめた口コミを出力する
with open(output_file, 'w', newline='',encoding='utf_8_sig') as f:
    writer = csv.writer(f)
    for area, reviews in area_reviews.items():
        # エリア名を先頭に追加し、口コミをまとめて一つの文章にする
        combined_review = " ".join(reviews)
        writer.writerow([area + combined_review])

print("処理が完了しました。")