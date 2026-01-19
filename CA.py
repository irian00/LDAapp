# -*- coding: utf-8 -*-
"""
Created on Mon May 20 23:13:16 2024

@author: honri
"""

# 既存の設定とインポート
import pandas as pd
import csv
from txt_preproc import Features

DATA_PATH = "C:\\Users\\honri\\Desktop\\Class_TextData\\"  # データのディレクトリを指定
infile = DATA_PATH + '1213\\Italian.csv'  # 入力ファイル（1行に1文書の語の集合）
orgfile = DATA_PATH + 'test\\Italian1.csv'  # 入力ファイル（語分割前の元の文）
outfile = DATA_PATH + 'Italian_mds.csv'  # MDSの結果ファイル
n_mojis = 2  # 文書クラスタリング結果を表示する際に、元のテキストを先頭から何字表示させるか

# words.csvから特徴語を読み込む（重複を取り除く）
words_file = DATA_PATH + '1213\\Italian_selectedwords.txt'
with open(words_file, 'r', encoding='utf_8_sig') as f:
    reader = csv.reader(f)
    selected_words = list(set(row[0] for row in reader))

# 語数をカウント
word_count = len(selected_words)

# 語と語数を表示
print(f'選択された語 ({word_count}語) = {selected_words}')

# ファイル（1行に1文書の語の集合）の読み込み
corpus = []  # CSVファイルの読み込み
with open(infile, 'r', encoding='utf_8_sig') as f:
    reader = csv.reader(f)
    for row in reader:
        corpus.append([w for w in row if len(w) > 0])
print(f'文書件数 = {len(corpus)} in ファイル{infile}')
print(corpus)

# 元の文を読み込んでおく（表示用）
df = pd.read_csv(orgfile, header=None)  # 単純なCSVファイルの読み込み
dlbs = [str(i+1) + ':' + text[:n_mojis] for i, text in enumerate(df[0])]  # 文書のラベルを生成
df_dlbs = pd.DataFrame(dlbs)  # 文書のラベル

# 自作の特徴選択方法
from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDFベクトライザを使用して文書-語行列を作成
vectorizer = TfidfVectorizer(vocabulary=selected_words)
X = vectorizer.fit_transform([' '.join(doc) for doc in corpus])

# Pandas DataFrameに変換
mat = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
print('TF-IDFマトリックス=\n', mat)

# 特徴選択により、語を含まなくってしまった文書を除去
errorrow = []  # 消去する行番号を記録
for index, row in mat.iterrows():
    values = row.values
    if sum(values) == 0.0:
        errorrow.append(index)  # 消去対象
print('削除されたレコード番号 =', errorrow)
X_train = mat.drop(mat.index[errorrow])  # データから消去
print(f'データX=\n{X_train}')
df_dlbs = df_dlbs.drop(mat.index[errorrow])  # 文書ラベルから削除
print(f'文書=\n{df_dlbs[0]}')

# 凝集型階層的クラスタリング (AHC)
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt
import japanize_matplotlib  # このモジュールは明示的には使用しないが、この1行は必要

def ahc_ward(X, labels, cut_v=1.0):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)  # 行ベクトルを単位ベクトルに変換
    rslt = linkage(X, method="ward", metric="euclidean")
    dendrogram(rslt, labels=labels, orientation='right')  # デンドログラム生成
    plt.show()
    pt = fcluster(rslt, cut_v, criterion='distance')  # 距離1.0で切断
    flat_p = []
    for clst, label in zip(pt, labels):
        flat_p.append((clst, label))
    return flat_p  # カットによる平坦な分割結果を戻す

# 文書のクラスタリングの実行
X = X_train.to_numpy()  # PandasのDataFrameをNumpy ndarrayに変換
flat_p = ahc_ward(X, list(df_dlbs[0]), cut_v=1.0)
print(f'文書の平坦な分割=\n{flat_p}')

# MDS: 多次元尺度構成法
from sklearn.manifold import MDS
from plotter import mds_plt

def mds(X, labels, n_comps=2):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)  # 行ベクトルを単位ベクトルに変換
    D = 1.0 - X @ X.T  # 1-cosを距離とする
    mds_ = MDS(n_components=n_comps, metric=True, dissimilarity='precomputed', normalized_stress='auto')
    dis = mds_.fit_transform(D)  # MDSの実行
    mds_plt(dis, labels, mds_.stress_, font_size=16)  # プロットの実行
    df1 = pd.DataFrame(dis)  # 座標データ
    df2 = pd.DataFrame(labels)  # ラベルデータ
    return pd.concat([df2, df1], axis=1)  # 座標とラベルを戻す

# 文書についてのMDS実行
df_doc = mds(X, list(df_dlbs[0]))
print(f'文書の座標=\n{df_doc}')

# 語についてのMDS実行
df_term = mds(X.T, selected_words)
print(f'語の座標=\n{df_term}')

# CA: 対応分析
from sklearn.feature_extraction.text import CountVectorizer

# 語のリストをwords.txtから読み込む
words_file = DATA_PATH + '1213\\China_selectedwords.txt'  # 特徴語のリストファイル
with open(words_file, 'r', encoding='utf_8_sig') as f:
    selected_words = [line.strip() for line in f.readlines()]  # 1行に1語

# 語数をカウント
word_count = len(selected_words)

# 語と語数を表示
print(f'選択された語（手動、{word_count}語） = {selected_words}')


# 特徴選択された語に限定して、tfをカウント
from sklearn.feature_extraction.text import CountVectorizer
newcorpus, newdoc_labels = [], []
features = set(selected_words)  # 手動選択された語でフィルタリング
for text, label in zip(corpus, df[0]):
    row = [word for word in text if word in features]
    print(row)
    if len(row) > 0:
        newcorpus.append(row)
        newdoc_labels.append(label[:n_mojis])
skcorpus = []
for text in newcorpus:  # X1は訓練データ
    s = text[0]  # 先頭の語
    for i in range(1, len(text)):
        if len(text[i]) > 0:  # 空の文字列でない場合
            s += (' ' + text[i])  # 追加
    skcorpus.append(s)  # リストに追加
print(corpus)

# CountVectorizerを使って語の出現頻度をカウント
vecs = CountVectorizer(ngram_range=(1, 1), analyzer='word')
X = vecs.fit_transform(skcorpus)
df_cross = pd.DataFrame(X.toarray(), 
                        columns=vecs.get_feature_names_out())
print(f'クロス集計（文書×語のtf）=\n{df_cross}')

# クロス集計の結果をCSVで保存
output_file = 'C:\\Users\\honri\\Desktop\\Class_TextData\\1213\\China_cross_tabulation.csv'  # ファイル名を指定
df_cross.to_csv(output_file, index=False, encoding='utf-8-sig')  # utf-8-sigを使用して文字化けを防ぐ

import mca
mca_rslt = mca.MCA(df_cross, benzecri=False) #一般化特異値分解の実行
AQ = mca_rslt.fs_r(N=2) #行のカテゴリの主座標
BQ = mca_rslt.fs_c(N=2) #列のカテゴリの主座標
Q2 = mca_rslt.L #特異値の2乗

from plotter import ca_plt
Q = np.sqrt(Q2)[:2]
#主座標（Principal coordinates）
ca_plt(AQ, BQ, Q, list(df_dlbs[0]), df_cross.columns)
#バイプロット
ca_plt(AQ, BQ*(1/Q), np.sqrt(Q2), list(df_dlbs[0]), df_cross.columns,
       line='column')

