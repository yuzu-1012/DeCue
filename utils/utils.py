import torch.optim as optim

def format_time(seconds):
    days, rem = divmod(int(seconds), 86400)  
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"