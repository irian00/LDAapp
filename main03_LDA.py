#-*- coding: utf-8 -*-
"""
Created on Wed Feb 14 11:06:48 2024
ゼミ：LDA main03
@author: Kazuaki Kishida

"""

# main03: HDP、LDAの実行
# CMD.exe Promptでの準備→「コピー」してから、CMD.exeに移り、「Cntl」+「v」
#  >pip install gensim==4.3.0

DATA_PATH = "C:\\Users\\honri\\Desktop\\Class_TextData\\" #データのディレクトリを指定
infile = DATA_PATH + '1213\\China_wc.csv' #入力ファイル（1行に1文書の語の集合）
orgfile = DATA_PATH + 'test\\China2.csv' #入力ファイル（語分割前の元の文）
outfile = DATA_PATH + '1213\\China_Italian_gensim.csv' #結果ファイル：LDAによる文書クラスタリングの結果
n_mojis = 50 #クラスタリング結果を表示する際に、元のテキストを先頭から何字表示させるか

#ファイル（1行に1文書の語の集合）の読み込み→SVMのときと同じ、main02の出力ファイル
import csv
corpus = [] #CSVファイルの読み込み
with open(infile, 'r', encoding='utf_8_sig') as f:
    reader = csv.reader(f)
    for row in reader:
        corpus.append([w for w in row if len(w) > 0])
print(f'文書件数 = {len(corpus)} in ファイル{infile}')

#元の文を読み込んでおく（表示用）→main02への入力ファイル
import pandas as pd
df = pd.read_csv(orgfile, header=None) #単純なCSVファイルの読み込み

#HDPの実行
import gensim
dic = gensim.corpora.dictionary.Dictionary(corpus) #辞書の生成
docs = [dic.doc2bow(text) for text in corpus] #hdpとldaへの入力データを作成
#HDPモデルによるクラスタ数（潜在トピック数）の自動推定
hdp = gensim.models.hdpmodel.HdpModel(docs, dic) #HDPモデルの実行
rslts = [hdp[doc] for doc in docs] #文書ごとに、各トピックの確率を取得
topic_set = set() #トピックを記録
for rslt in rslts: #文書（テキスト）ごとに処理
    max_score = max(rslt, key=lambda x: x[1]) #最大値を取得
    topic_set.add(max_score[0]) #最大トピックの通し番号を記録
n_topics = len(topic_set) #トピック数（クラスタ数）を取得
print("推定された潜在トピック数=", n_topics) #推定されたクラスタ数をコンソール表示

#トピック数を手動で指定した場合には、以下の文を書き換えて、コメントアウト
n_topics = 5

#LDAの実行
lda = gensim.models.ldamodel.LdaModel(corpus=docs, id2word=dic, #LDAの実行
                                      num_topics=n_topics, iterations=5000) 
clusters = [[] for i in range(n_topics)] #クラスタごとの元のテキストを格納
for score, text in zip(lda[docs], df[0]): #文書ごとに処理
    max_score = max(score, key=lambda x: x[1]) #最大値を取得
    clusters[max_score[0]].append(text) #当該クラスタに元テキストを保管
print(f'クラスタごとの主要語=\n{lda.print_topics()}') #クラスタごとに主要語をコンソール表示（参考）

#ファイルへの結果の書き出し
#予想される実行時エラー：PermissionError　書き出すファイルがExcelで表示されている→閉じる
tms = lda.show_topics(num_topics=n_topics, num_words=20, 
                      formatted=False) #トピックごとの語と確率を取得
with open(outfile, 'w', encoding='utf_8_sig') as f: #ファイル出力の実行   
    f.write('クラスタ番号,文書\n')
    for k in range(n_topics): #クラスタごとに元のテキストをファイル出力
        for text in clusters[k]:
            f.write(str(k+1) + ',' + text[:n_mojis] + '\n')
    f.write('クラスタ番号,語,確率\n')
    for dat in tms: #クラスタごとに語の確率を出力
        for tp in dat[1]:
            f.write(str(dat[0]+1) + ',' + tp[0] + ',' + 
                    str(tp[1]) + '\n')
            
import re #正規表現モジュール
import mojimoji as mj #半角を全角に変換：バージョンは0.0.12
from janome.analyzer import Analyzer #バージョン：0.4.2
from janome.tokenfilter import POSKeepFilter, LowerCaseFilter,ExtractAttributeFilter
class Tokenizer: #日本語トークナイザ（Janomeを利用）
    def __init__(self): #Janomeを実装
        jm = Analyzer(token_filters=[POSKeepFilter(['名詞']),
              LowerCaseFilter(),
              ExtractAttributeFilter('surface')])
        self.run = jm.analyze #トークナイザを登録
    def __call__(self, texts): #名詞抽出の実行
        texts2 = [re.sub(r'[\d,]+(\.\d+)?', '', text)
              for text in texts] #数字を削除
        data = [list(self.run(mj.han_to_zen(text)))
            for text in texts2] #全角に変換した後，名詞抽出
        return data

class Vocab: #文字列としての語をID（通し番号）に変換するクラス
    def __init__(self):
        self.wrd2idx = {} #キー：token，値：indexの辞書
        self.idx2wrd = {} #キー：index，値：tokenの辞書
    def add_token(self, token): #トークンの追加
        if token not in self.wrd2idx: #初出の場合
            self.wrd2idx[token] = len(self.wrd2idx)
            self.idx2wrd[len(self.idx2wrd)] = token
    def lookup_idx(self, token): #ID（通し番号）の探索
        return self.wrd2idx.get(token, -1)
    def lookup_word(self, idx):
        return self.idx2wrd[idx] #添え字が範囲外ならエラー
    def __len__(self): #登録されている語数を返す
        return len(self.wrd2idx)

import pandas as pd  #Pandasを利用して読み込む
DATA_PATH = "C:\\Users\\honri\\Desktop\\Class_TextData\\"  #フォルダを指定
#入力ファイルの指定
infile = DATA_PATH + 'test\\0916china2.csv'  #入力ファイル名
outfile = DATA_PATH + "test\\0916LDA_rslt.csv" #クラスタリングの結果ファイル
df = pd.read_csv(infile, header=None, encoding='utf-8',
                 delimiter=',')  # '\t'とすればTSVも読める
print(df.head())

tkn = Tokenizer() #トークナイザの実装
token_list = tkn(df[0]) #名詞抽出の実行
rawdata, texts = [], [] #語分割で1語以上残ったレコードのリスト
for tokens, text in zip(token_list, df[0]):
    if len(tokens) > 0: #1語以上のものを保存
        rawdata.append(tokens) #トークンのlist
        texts.append(text) #テキストデータ（クラスタ表示用）
print(f'語分割後のレコード数={len(rawdata)}')

#sklearn用にデータを変換
#文書データの形式変換:['西洋','料理','方法']→['西洋 料理 方法']
skcorpus = []
for text in rawdata: #X1は訓練データ
    s = text[0] #先頭の語
    for i in range(1, len(text)):
        if len(text[i]) > 0: #空の文字列でない場合
            s += (' ' + text[i]) #追加
    skcorpus.append(s) #リストに追加
print(skcorpus[0]) #コンソールで先頭レコード確認

#tf-idfの計算　注：scikit-learn（sklearn）のバージョンは1.2.1
import pandas as pd #バージョン：1.5.3
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(token_pattern=u'(?u)\\b\\w+\\b',
                             min_df=2) #最小出現文書数
tfidf = vectorizer.fit_transform(skcorpus) #テキストデータの入力
mat = pd.DataFrame(tfidf.toarray()) #tf-idf行列の取得
print(mat.head()) #コンソールで先頭確認

#コーパス中の語彙を作成しておく
sk_vocab = Vocab() #Vocabインスタンス生成
for word in vectorizer.get_feature_names_out(): #語のリスト取得
    sk_vocab.add_token(word) #語彙に追加

#tf-idf重みによる特徴選択
n_features = len(sk_vocab) #選択する語の総数
mat.loc['Total'] = mat.sum(numeric_only=True) #tf-idfの合計を計算
mat2 = mat.sort_values(by='Total',
                       axis=1, ascending=False) #列方向に降順ソート
mat3 = mat2.iloc[0:len(mat2)-1, 0:n_features] #合計欄は落とす
#選択された語のリストに基づく語彙を作成
vocab = Vocab() #Vocabインスタンス生成
for idx in list(mat3.columns): #列名に語のIDが引き継がれている
    vocab.add_token(sk_vocab.lookup_word(idx)) #選択された語を追加
print(vocab.wrd2idx) #コンソールで確認

#選択された語のみで、テキストデータを構成し直す
corpus, texts2 = [], []
for doc, text in zip(rawdata, texts):
    dat = [w for w in doc if vocab.lookup_idx(w) > -1] #辞書の探索
    if len(dat) > 0: #選択された語を1語以上有するレコードを記録
        corpus.append(dat) #テキストデータ
        texts2.append(text) #テキストデータ（クラスタ表示用）
print(corpus)

import tomotopy as tp

n_ites = 5000 #サンプリング回数
n_topics = 5 #潜在トピック数
n_mojis = 100 #クラスタ出力時のテキストの字数上限

#モデルの初期化とデータの入力
mdl = tp.LDAModel(k=n_topics, seed=123)
for text in corpus: #corpusの例：[['東京','日本'],['大阪']]
    mdl.add_doc(text) #1文書ずつ追加

#学習段階
for i in range(0, n_ites, 10): #10回刻みで対数尤度を表示
    mdl.train(iter=10, workers=1)
    print('Iteration: {}\tLog-likelihood: {}'.
          format(i, mdl.ll_per_word))
mdl.summary(topic_word_top_n=20) #結果のコンソール表示

#文書のクラスタリング
clusters = [[] for i in range(n_topics)] #クラスタごとの元のテキスト
pred = [] #文書ごとのクラスタ番号の予測
cl_nos = set() #文書クラスタ数の計算用
docno = 0 #文書番号（0からの通し番号）
for doc, text in zip(mdl.docs, texts2): #文書ごとに処理
    cl = doc.get_topics(top_n=1) #文書ごとに上位トピックを取得
    #当該クラスタにデータ保管
    clusters[cl[0][0]].append([docno, text]) #クラスタ生成
    pred.append(cl[0][0]) #文書ごとの潜在トピック番号（予測）
    cl_nos.add(cl[0][0]) #クラスタ番号の確認用の措置
    docno += 1 #文書の通し番号を更新

#最終的な文書クラスタ数を算出
print(f'\n文書クラスタ数：{len(cl_nos)}, トピック番号={cl_nos}')

#ファイルへの結果の書き出し
with open(outfile, 'w', encoding='utf_8_sig') as f: #ファイル出力
    f.write('クラスタ番号,文書番号,テキスト\n')
    for k, cluster in enumerate(clusters): #クラスタごとに処理
        for dat in cluster:
            f.write(str(k+1) + ',' + str(dat[0]) + ',' +
                    dat[1][:n_mojis] + '\n') #元のテキストを出力
    f.write('クラスタ番号,語,確率\n')
    for k in range(mdl.k): #クラスタごとに語の確率を出力
        words = mdl.get_topic_words(k, top_n=20)
        for wd in words:
            f.write(str(k+1) + ',' + wd[0] + ',' +
                    str(wd[1]) + '\n')
