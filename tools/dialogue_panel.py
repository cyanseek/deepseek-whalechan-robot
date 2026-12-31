"""Local native control panel; sends text, never joint targets."""
import argparse
import io
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk
import urllib.request
from PIL import Image,ImageTk

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=18852);p.add_argument('--profile',choices=['VD25','VD26','VD28','VD29'],default='VD25');p.add_argument('--behaviors',action='store_true')
    p.add_argument('--green-light', action='store_true')
    args=p.parse_args()
    endpoint=f'http://127.0.0.1:{args.port}'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    root=tk.Tk();root.title('鲸鱼娘 · '+args.profile+' 具身仿真交互');root.geometry('1100x790')
    picture=ttk.Label(root);picture.pack(fill='both',expand=True)
    status=tk.StringVar(value='连接仿真中…');ttk.Label(root,textvariable=status,font=('Microsoft YaHei',11)).pack(anchor='w',padx=15)
    reply=tk.StringVar();ttk.Label(root,textvariable=reply,font=('Microsoft YaHei',11),wraplength=1050,justify='left').pack(anchor='w',padx=15)
    row=ttk.Frame(root);row.pack(fill='x',padx=15,pady=10)
    text=tk.StringVar();entry=ttk.Entry(row,textvariable=text,font=('Microsoft YaHei',12));entry.pack(side='left',fill='x',expand=True)
    jobs=queue.Queue();updates=queue.Queue(maxsize=2);closed=threading.Event()
    def send(value=None):
        value=value if value is not None else text.get()
        if value.strip():jobs.put(('/command', {'text': value}));text.set('')
    ttk.Button(row,text='发送',command=send).pack(side='left',padx=6);entry.bind('<Return>',lambda e:send())
    ttk.Button(row,text='新对话',command=lambda:send('新对话')).pack(side='left',padx=6)
    buttons=ttk.Frame(root);buttons.pack(fill='x',padx=15,pady=8)
    for label,value in [('过来（红色标记）','过来'),('挥手','挥手'),('摆尾','摆尾'),('停一下','停一下')]+([('小跳','跳一下')] if args.profile=='VD26' else []):
        ttk.Button(buttons,text=label,command=lambda v=value:send(v)).pack(side='left',padx=5)
    if args.profile=='VD29':
        feedback=ttk.Frame(root);feedback.pack(fill='x',padx=15,pady=4)
        for word in ('点头','摇头','向左看','向右看'):
            ttk.Button(feedback,text=word,command=lambda v=word:send(v)).pack(side='left',padx=5)
    if args.behaviors:
        routines=ttk.Frame(root);routines.pack(fill='x',padx=15,pady=4)
        shortcuts = ('打个招呼','看看左右') if args.profile == 'VD29' else ()
        for word in shortcuts + ('继续','取消任务'):
            ttk.Button(routines,text=word,command=lambda v=word:send(v)).pack(side='left',padx=5)
        if args.green_light:
            ttk.Label(routines, text='场景信号').pack(side='left', padx=10)
            for label, on in [('亮绿灯', True), ('熄灯', False)]:
                ttk.Button(routines, text=label, command=lambda v=on: jobs.put(
                    ('/signal', {'on': v}))).pack(side='left', padx=5)
            for label, on in [('冻结相机', False), ('恢复相机', True)]:
                ttk.Button(routines, text=label, command=lambda v=on: jobs.put(
                    ('/camera', {'on': v}))).pack(side='left', padx=5)
    hint = ('点击“过来”后亮绿灯。熄灯或画面过期会收步。恢复相机不会解除人工暂停，仍需点击“继续”。' if args.green_light
            else '“过来”使用相机可见红标记。停止会完成收步，运行结束后自动关闭面板。')
    ttk.Label(root,text=hint).pack(anchor='w',padx=15,pady=5)
    ttk.Label(root,text='“新对话”清空本次聊天上下文并取消旧任务；已有运行记录保留。').pack(anchor='w',padx=15)
    def worker():
        while not closed.is_set():
            try:
                while not jobs.empty():
                    path, payload = jobs.get_nowait()
                    request=urllib.request.Request(endpoint+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                    with opener.open(request,timeout=2) as response:response.read()
                with opener.open(endpoint+'/state',timeout=2) as response:state=json.load(response)
                with opener.open(endpoint+'/frame.jpg',timeout=2) as response:raw=response.read()
                if updates.full():updates.get_nowait()
                updates.put_nowait((state,raw,None))
            except Exception:
                if not updates.full():updates.put_nowait((None,None,'仿真尚未连接，或本次运行已结束。'))
            closed.wait(.10)
    refresh_job=None
    def refresh():
        nonlocal refresh_job
        while not updates.empty():
            state,raw,error=updates.get_nowait()
            if error:status.set(error)
            else:
                names={'idle':'等待指令','thinking':'正在理解','waiting_for_support':'先站稳，再执行','approach':'走近标记',
                       'wave':'挥手','tail':'摆尾','jump':'准备小跳与落地','nod':'点头','shake':'摇头',
                       'look_left':'向自己的左边看','look_right':'向自己的右边看','stopping':'正在收步与回正','stopped':'已经停稳','complete':'动作完成',
                       'arrived':'到达标记附近','settling_at_target':'正在站稳','lost':'目标丢失','reply':'回应','model_error':'请重试'}
                backend='DeepSeek 已接入' if state.get('backend')=='deepseek' else '离线指令模式'
                behavior=state.get('behavior',{})
                extra=''
                if behavior.get('can_resume'):
                    extra = ' | 已暂停，可继续' if state['status']=='stopped' else ' | 任务已保留，等待停稳'
                elif behavior.get('status')=='failed':
                    extra = ' | 任务未完成'
                elif behavior.get('status')=='timed_out':
                    extra = ' | 任务已超时'
                if behavior.get('remaining'):extra+=' | 剩余 '+str(len(behavior['remaining']))+' 个动作'
                if 'camera' in state:
                    camera = state['camera']
                    if not camera['on'] or camera['stale']:
                        extra += ' | ' + ('画面过期' if camera['stale'] else '画面冻结')
                status.set(f"{backend} | {names.get(state.get('status'),state.get('status',''))} | 仿真 {state.get('sim_s',0):.1f}s"+extra)
                reply.set('鲸鱼娘：'+state.get('reply',''))
                if raw:
                    im=Image.open(io.BytesIO(raw));im.thumbnail((1080,607));photo=ImageTk.PhotoImage(im)
                    picture.configure(image=photo);picture.image=photo
        refresh_job=root.after(80,refresh)
    def close():
        closed.set()
        if refresh_job is not None:
            root.after_cancel(refresh_job)
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    threading.Thread(target=worker,daemon=True).start();refresh();entry.focus_set();root.mainloop()

if __name__=='__main__':main()
