from pathlib import Path
import json, webbrowser, math
from http.server import HTTPServer, BaseHTTPRequestHandler
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,LabelEncoder
import joblib

ROOT = Path(__file__).resolve().parent
cats = ['agent','market_segment','country','distribution_channel','deposit_type','customer_type']
nums = ['lead_time','adr','required_car_parking_spaces','total_of_special_requests','previous_cancellations','previous_bookings_not_canceled','stays_in_week_nights','adults']
fields = cats + nums + ['is_repeated_guest']

def prepare(raw):
    df = raw.drop_duplicates().copy()
    df['children'] = df.children.fillna(0)
    df['agent'] = df.agent.fillna(0).astype(int).astype(str)
    df = df[(df.adr >= 0) & ((df.adults+df.children+df.babies)>0)]
    train,_ = train_test_split(df,test_size=.2,random_state=42,stratify=df.is_canceled)
    train = train[fields].copy()
    train['country'] = train.country.fillna(train.country.mode()[0])
    stats = {}
    for k in ['lead_time','adr','stays_in_week_nights']:
        x = train[k].astype(float)
        mu,sd = x.mean(),x.std()
        if sd > 0:
            ok = ((x-mu)/sd).abs() <= 3
            median = x[ok].median()
            if k!='adr': median=round(median)
            stats[k]=(mu,sd,median)
            train[k]=x.where(ok,median)
    enc = {k:LabelEncoder().fit(train[k]) for k in cats}
    scaler=MinMaxScaler().fit(train[nums])
    return stats,enc,scaler

def transform(row,prep,columns):
    stats,enc,scaler=prep
    x=pd.DataFrame([row],columns=fields)
    changed=[]
    for k in nums+['is_repeated_guest']:
        v=float(row[k])
        if not math.isfinite(v) or v<0 or (k!='adr' and not v.is_integer()) or (k=='is_repeated_guest' and v>1):
            raise ValueError('Check '+k)
        if k in stats:
            mu,sd,med=stats[k]
            if abs((v-mu)/sd)>3:
                v=med
                changed.append(k.replace('_',' '))
        x[k]=v
    x[nums]=scaler.transform(x[nums])
    for k in cats:
        x[k]=enc[k].transform([str(row[k])])
    x=pd.get_dummies(x,columns=cats,dtype=np.float32)
    if set(x.columns)-set(columns):
        raise ValueError('Category mismatch. Check the training CSV.')
    return x.reindex(columns=columns,fill_value=0).astype(np.float32),changed

class Handler(BaseHTTPRequestHandler):
    def send_data(self,data,status=200):
        html=isinstance(data,bytes)
        body=data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',('text/html' if html else 'application/json')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path=='/': self.send_data((ROOT/'StayWise.html').read_bytes())
        elif self.path=='/options': self.send_data(options)
        else: self.send_error(404)
    def do_POST(self):
        if self.path!='/predict' or self.headers.get_content_type()!='application/json':
            return self.send_error(400)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<8192: raise ValueError('Invalid form')
            row=json.loads(self.rfile.read(size))
            x,changed=transform(row,prep,columns)
            p=model.predict_proba(x)[0,list(model.classes_).index(1)]
            self.send_data(dict(p=float(p),changed=changed))
        except Exception as e:
            self.send_data(dict(error=str(e)),400)

if __name__=='__main__':
    def locate(name):
        for d in [ROOT,ROOT.parent,ROOT.parent/'models',Path.cwd()]:
            if (d/name).is_file(): return d/name
        raise SystemExit('Missing '+name+' — see README.txt. Open StayWise.html for a preview.')
    model,columns=joblib.load(locate('staywise.joblib'))
    prep=prepare(pd.read_csv(locate('hotel_bookings.csv')))
    options={k:v.classes_.tolist() for k,v in prep[1].items()}
    expected=set(nums+['is_repeated_guest'])|{f'{k}_{i}' for k in cats for i in range(len(options[k]))}
    if expected!=set(columns) or len(columns)!=model.n_features_in_:
        raise SystemExit('Training columns do not match this CSV.')
    with HTTPServer(('127.0.0.1',8501),Handler) as server:
        print('StayWise running at http://127.0.0.1:8501')
        webbrowser.open('http://127.0.0.1:8501')
        server.serve_forever()
