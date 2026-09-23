# Firebase Frontend Setup Guide

## Overview

TRACE uses **Firebase Authentication** for secure login and **Cloud Firestore** to store user profiles, policy reports, and graph snapshots.

---

## Step 1: Register a Web App in Firebase Console

1. Open [Firebase Console → Project `trace-d9c77`](https://console.firebase.google.com/project/trace-d9c77)
2. Click the **gear icon ⚙️** → **Project Settings**
3. Scroll to **Your apps** section
4. Click the **`</>`** (Web) icon or **Add app** → choose **Web**
5. App nickname: `TRACE Web` → click **Register app**
6. Copy the `firebaseConfig` object shown

---

## Step 2: Fill in `frontend/.env.local`

Open `D:\projects\trace\frontend\.env.local` and paste the values:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1

NEXT_PUBLIC_FIREBASE_API_KEY=AIzaSy...            ← from firebaseConfig.apiKey
NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN=trace-d9c77.firebaseapp.com
NEXT_PUBLIC_FIREBASE_PROJECT_ID=trace-d9c77
NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET=trace-d9c77.appspot.com
NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID=102875...  ← from firebaseConfig.messagingSenderId
NEXT_PUBLIC_FIREBASE_APP_ID=1:102875...:web:abc123  ← from firebaseConfig.appId
```

---

## Step 3: Enable Email/Password Sign-In

1. Firebase Console → **Authentication** → **Sign-in method** tab
2. Click **Email/Password** → toggle **Enable** → **Save**

---

## Step 4: Set Firestore Security Rules

Firebase Console → **Firestore Database** → **Rules** tab → paste:

```
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    // Users can only read/write their own profile
    match /users/{uid} {
      allow read, write: if request.auth != null && request.auth.uid == uid;
    }
    // Authenticated users can read/write policy reports
    match /policy_reports/{reportId} {
      allow read, write: if request.auth != null;
    }
    // Graph snapshots: read only by authenticated users, write by backend only
    match /graphs/{doc} {
      allow read: if request.auth != null;
      allow write: if false;
    }
    match /graph_snapshots/{snapId} {
      allow read: if request.auth != null;
      allow write: if false;
    }
  }
}
```

Click **Publish**.

---

## Step 5: Start the Full Stack

Open **two PowerShell terminals**:

**Terminal 1 — Backend:**
```powershell
cd D:\projects\trace\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Frontend:**
```powershell
cd D:\projects\trace\frontend
npm run dev
```

Navigate to **http://localhost:3000**

You will be redirected to the **TRACE Login page**.

---

## Auth Flow

```
http://localhost:3000
    ↓
middleware.ts checks 'trace_firebase_session' cookie
    ↓ no cookie
Redirect to /login
    ↓
User logs in with Firebase Email/Password
    ↓
Firebase returns ID Token
    ↓
Client sets cookie: trace_firebase_session=1
Backend receives ID token: POST /api/v1/firebase/auth/sync
Firestore /users/{uid} is created/updated
    ↓
Redirect to /dashboard
    ↓
Header shows real name, email, role from Firestore
Sidebar shows Sign Out button
```

---

## Test Credentials (First Run)

Register a new account on the login page:
- **Email**: any valid email
- **Password**: min 8 characters
- **Role**: Compliance Analyst / Officer / Legal Counsel

Or use the demo mode backend credentials (set in `backend/.env`):
- **Demo Email**: `demo@trace.ai`
- **Demo Password**: `password123`

> ⚠️ Demo credentials only work with the FastAPI backend (`/auth/login`). For Firebase, register a new account on the login page.
