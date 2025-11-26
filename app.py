import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# სათაურის დაწერა
st.title("🎨 AI ფერების ექსპერტი")
st.write("მე ვასწავლი ნეირონულ ქსელს თბილი და ცივი ფერების გარჩევას RGB კოდით.")

# --- 1. მონაცემების მომზადება ---

# მე ვქმნი ფუნქციას, რომელიც აგენერირებს შემთხვევით ფერებს სწავლებისთვის
def get_training_data(n=1000):
    # ვაგენერირებ 1000 ფერს. თითოეულს აქვს 3 კომპონენტი (R, G, B) 0-დან 255-მდე
    # აქ მე ვიყენებ numpy-ს შემთხვევითობას
    data = np.random.rand(n, 3) * 255
    labels = []
    
    for r, g, b in data:
        # აქ მე ვწერ მარტივ ლოგიკას, რომ "მასწავლებელი" ვიყო მოდელისთვის
        # თუ წითელი მეტია ლურჯზე, პირობითად ჩავთვალოთ "თბილად" (1), თუ არა - "ცივად" (0)
        if r > b:
            labels.append([1.0]) # თბილი
        else:
            labels.append([0.0]) # ცივი
            
    # ბოლოს ყველაფერს ვაქცევ PyTorch-ის ტენზორებად, რომ მოდელმა წაიკითხოს
    # ფერებს ვყოფ 255-ზე, რომ რიცხვები იყოს 0-დან 1-მდე (ნორმალიზაცია) - ეს ეხმარება სწავლას
    return torch.tensor(data/255.0, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)

# --- 2. მოდელის არქიტექტურა ---

class ColorNet(nn.Module):
    def __init__(self):
        super(ColorNet, self).__init__()
        # მე ვქმნი პირველ ფენას: შემოდის 3 სიგნალი (R, G, B) და გადადის 8 ნეირონში
        self.layer1 = nn.Linear(3, 8)
        # მე ვქმნი მეორე ფენას: 8 ნეირონიდან გადავდივარ 1 პასუხზე (თბილი თუ ცივი?)
        self.output = nn.Linear(8, 1)
        # აქტივაციის ფუნქცია Sigmoid - პასუხს აქცევს ალბათობად 0-სა და 1-ს შორის
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU() # ეს "აფილტრავს" უარყოფით სიგნალებს

    def forward(self, x):
        # აქ მე ვიწერ გზას, რომელსაც მონაცემი გადის
        x = self.layer1(x)
        x = self.relu(x)   # ვიყენებ ReLU-ს შუაში
        x = self.output(x)
        x = self.sigmoid(x) # საბოლოო პასუხი
        return x

# მე ვქმნი მოდელის ინსტანციას
model = ColorNet()

# მე ვირჩევ შეცდომის მთვლელს (BCELoss კარგია კლასიფიკაციისთვის - 0 ან 1)
criterion = nn.BCELoss()
# მე ვირჩევ ოპტიმიზატორს (Adam - უფრო ჭკვიანია ვიდრე SGD)
optimizer = optim.Adam(model.parameters(), lr=0.01)

# --- 3. ინტერფეისი და სწავლება ---

if st.sidebar.button("🧠 მოდელის გაწვრთნა"):
    # ვიღებ მონაცემებს
    X_train, y_train = get_training_data()
    
    # პროგრეს ბარი
    bar = st.sidebar.progress(0)
    status = st.sidebar.empty()
    
    epochs = 500
    for epoch in range(epochs):
        # 1. ვაკეთებ პროგნოზს
        outputs = model(X_train)
        # 2. ვითვლი რამდენად შევცდი
        loss = criterion(outputs, y_train)
        
        # 3. ვასუფთავებ ძველ გრადიენტებს
        optimizer.zero_grad()
        # 4. ვითვლი ახალ გრადიენტებს (საით წავიდე?)
        loss.backward()
        # 5. ვდგამ ნაბიჯს - ვანახლებ წონებს
        optimizer.step()
        
        if epoch % 50 == 0:
            bar.progress(epoch/epochs)
            status.text(f"შეცდომა: {loss.item():.4f}")
            
    bar.progress(100)
    status.text("სწავლება დასრულდა!")
    
    # მოდელის შენახვა (სესიის განმავლობაში)
    st.session_state['model_trained'] = True
    # წონების შენახვა შეგვიძლია ასე, მაგრამ მარტივად state_dict-ს ვიყენებ მეხსიერებაში
    st.session_state['model_state'] = model.state_dict()

# --- 4. ტესტირება ---

st.divider()
st.subheader("შეამოწმე შედეგი")

# თუ მოდელი უკვე გაწვრთნილია, ჩავტვირთოთ ნასწავლი "ტვინი"
if 'model_trained' in st.session_state:
    model.load_state_dict(st.session_state['model_state'])
    
    # ფერის ამრჩევი
    color_hex = st.color_picker("აირჩიე ფერი", "#00f900")
    
    # Hex კოდის გადაყვანა RGB-ში
    # მე ვჭრი '#' სიმბოლოს და ვყოფ ნაწილებად
    r = int(color_hex[1:3], 16)
    g = int(color_hex[3:5], 16)
    b = int(color_hex[5:7], 16)
    
    st.write(f"RGB კოდი: ({r}, {g}, {b})")
    
    # მოდელისთვის მომზადება (ისევ 0-1 დიაპაზონში და ტენზორად)
    input_tensor = torch.tensor([[r/255.0, g/255.0, b/255.0]], dtype=torch.float32)
    
    # მოდელს ვეკითხები აზრს (no_grad ნიშნავს, რომ აქ სწავლა არ მინდა, მხოლოდ პასუხი)
    with torch.no_grad():
        prediction = model(input_tensor)
        prob = prediction.item() # ალბათობა
    
    # შედეგის გამოტანა
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            f'<div style="background-color:{color_hex}; width:100px; height:100px; border-radius:10px;"></div>', 
            unsafe_allow_html=True
        )
    
    with col2:
        if prob > 0.5:
            st.success(f"ეს არის **თბილი** ფერი! 🔥 (ალბათობა: {prob:.2f})")
        else:
            st.info(f"ეს არის **ცივი** ფერი! ❄️ (ალბათობა: {1-prob:.2f})")
else:
    st.warning("ჯერ დააჭირე მარცხნივ ღილაკს 'მოდელის გაწვრთნა', რომ AI-მ ისწავლოს.")