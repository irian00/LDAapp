# -*- coding: utf-8 -*-
"""
Created on Wed Sep 18 09:17:05 2024

@author: honri
"""

# 既存の設定とインポート
import pandas as pd
import csv
from txt_preproc import Features

DATA_PATH = "C:\\Users\\honri\\Desktop\\Class_TextData\\"  # データのディレクトリを指定
infile = DATA_PATH + '1213\\China_wc.csv'  # 入力ファイル（1行に1文書の語の集合）
orgfile = DATA_PATH + 'test\\china2.csv'  # 入力ファイル（語分割前の元の文）
outfile = DATA_PATH + 'mds_china.csv'  # MDSの結果ファイル
n_mojis = 2  # 文書クラスタリング結果を表示する際に、元のテキストを先頭から何字表示させるか

# words.csvから特徴語を読み込む（重複を取り除く）
words_file = DATA_PATH + '1213\\China_selectedwords.txt'
with open(words_file, 'r', encoding='utf_8_sig') as f:
    reader = csv.reader(f)
    selected_words = list(set(row[0] for row in reader))

print('選択された語=', selected_words)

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
words_file = DATA_PATH + '1213\\China_selectedwords.txt' # 特徴語のリストファイル
with open(words_file, 'r', encoding='utf_8_sig') as f:
    selected_words = [line.strip() for line in f.readlines()] # 1行に1語

print('選択された語（手動）=', selected_words)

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


##0917　岸田先生作

import pandas as pd
crfile = "C:\\Users\\honri\\Desktop\\Class_TextData\\1213\\China_cross_tabulation.csv"
df_old = pd.read_csv(crfile)
print(df_old.head())
print(df_old.columns)
df = df_old.drop(df.columns[0], axis=1)
df
print(df_old.head())
print(df_old.columns)

from scipy import stats
chi2, p, dof, exp = stats.chi2_contingency(df, correction=False)
print("期待度数", "\n", exp)
print("自由度：", dof)
print("カイ二乗値：", chi2)
print("p値：", p)

n = sum(df.sum(axis=1).values.tolist()) #標本サイズの計算
df_p = df.apply(lambda x: x/n) #nijを標本サイズnで割る
pj = df_p.sum(axis = 0).values.tolist() #各列の合計
print("pj=\n", pj)
pi = df_p.sum(axis = 1).values.tolist() #各行の合計
print("pi=\n", pi)
pij = df_p.values.tolist()
print("pij=\n", pij)
fij_1 = [] #ピアソン残差を格納
for i in range(len(pi)):
    dat = [pij[i][j]/(pi[i]*pj[j])-1.0 for j in range(len(pj))]
    fij_1.append(dat) #追加
print("fij-1=\n", fij_1)

import numpy as np
import scipy.linalg
#GSVDの実行
#https://github.com/Darwin2011/GSVD
def gsvd(a, m, w):
    """
    :param a: Matrix to GSVD
    :param m: 1st Constraint, (u.T * m * u) = I
    :param w: 2nd Constraint, (v.T * w * v) = I
    :return: (u ,s, v)
    """
    (aHeight, aWidth) = a.shape
    (mHeight, mWidth) = m.shape
    (wHeight, mWidth) = w.shape
    assert(aHeight == mHeight)
    assert(aWidth == mWidth)
    
    mSqrt = scipy.linalg.sqrtm(m)
    wSqrt = scipy.linalg.sqrtm(w)
    mSqrtInv = np.linalg.inv(mSqrt)
    wSqrtInv = np.linalg.inv(wSqrt)
    
    _a = np.dot(np.dot(mSqrt, a), wSqrt)
    (_u, _s, _v) = np.linalg.svd(_a)
    
    u = np.dot(mSqrtInv, _u)
    v = np.dot(wSqrtInv, _v.T).T
    s = _s
    return (u, s, v)

from numpy.linalg import matrix_rank
m = np.diag(pi) #ベクトル→対角行列
w = np.diag(pj) #同上
fij_1 = np.array(fij_1) #ndarrayに変換
a, q, b = gsvd(fij_1, m, w) #GSVDの実行
rank = matrix_rank(fij_1) #ランクの計算
A = a[:, :rank] #ランクの分、要素を抽出
print("A=\n", A.round(2))
Q = q[:rank] #ランクの分、要素を抽出
print("Q=\n", Q.round(2))
BT = b[:rank, :] #ランクの分、要素を抽出
print("B=\n", BT.T.round(2))

print(A.shape)
print(BT.shape)

Q2 = Q * Q
print(Q2)
print(sum(Q2)*117)
Q2 = (Q2 / sum(Q2) * 100).round(2)

#対応分析の実行（プロット）
import matplotlib.pyplot as plt
def ca_plt(A, B, Q, label1, label2, line=None):
    #GSVDの結果：W=AQB^T
    #label1:列方向のラベルのリスト、label2:行方向のラベルのリスト
    font1 = "MS Gothic" #フォントの種類
    font_size = 14 #プロット中のフォントの大きさ
    font_size2 = 14 #軸目盛のフォントの大きさ
    max_v = max(A.max(), B.max()) #最大値を求める
    min_v = min(A.min(), B.min()) #最小値を求める
    ty = max_v / 5 #ラベルが横にはみ出る場合には「5」を小さくする
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set(xlim=(min_v-ty, max_v+ty),
           ylim=(min_v-ty, max_v+ty)) #プロットの範囲を設定
    for i in range(A.shape[0]): #行方向の変数のプロット
        x = A[i][0] #x座標
        y = A[i][1] #y座標
        ax.text(x, y, label1[i], size=font_size,
                horizontalalignment="center",
                verticalalignment="center", fontname=font1,
                color="k")
        if line == 'row': #バイプロットにおける線の描画
            plt.plot([0, x], [0, y], color="red")
    for i in range(B.shape[0]): #列方向の変数のプロット
        x = B[i][0] #x座標
        y = B[i][1] #y座標
        ax.text(x, y, label2[i], size=font_size,
                horizontalalignment="center",
                verticalalignment="center", fontname=font1,
                color="g")
        if line == 'column': #バイプロットにおける線の描画
            plt.plot([0, x], [0, y], color="red")
    #原点を指し示す点線を引く
    w = (0 - min_v + 1.2*ty) / (max_v - min_v + 2*ty)
    ax.axhline(y=0, xmin=0, xmax=w, color="k",
              linestyle="dashed", lw=1)
    ax.axvline(x=0, ymin=0, ymax=w, color="k",
               linestyle="dashed", lw=1)
    #X軸とY軸のラベルの設定
    Q2 = Q * Q #特異値の2乗
    Q2 = (Q2 / sum(Q2) * 100).round(2) #％を計算
    x_label = "成分１：" + str(Q2[0]) + "％" #軸ラベル作成
    ax.set_xlabel(x_label, fontname=font1, size=font_size)
    y_label = "成分２：" + str(Q2[1]) + "％" #軸ラベル作成
    ax.set_ylabel(y_label, fontname=font1, size=font_size)
    ax.tick_params(axis="x", labelsize=font_size2) #軸目盛の文字サイズ
    ax.tick_params(axis="y", labelsize=font_size2) #同上
    plt.show() #描画実行

#主座標（Principal coordinates）
ca_plt(A*Q, BT.T*Q, Q, df_old['エリア'], df.columns)