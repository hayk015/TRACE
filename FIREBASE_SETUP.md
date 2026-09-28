# Firebase Setup

TRACE uses Firebase Authentication for browser sign-in and Firebase Storage for document bytes. Firebase Admin credentials are used only by FastAPI; they must never be placed in frontend variables.

## Firebase project

1. Create or select a Firebase project and register a Web App.
2. Enable **Authentication > Sign-in method > Email/Password**.
3. Enable **Cloud Storage** and select a bucket. Use the same project and bucket for the browser SDK and Firebase Admin SDK.
4. Add local and deployed frontend hostnames to **Authentication > Settings > Authorized domains**.
5. Copy the Web App configuration into `frontend/.env.local` for local work and the matching `NEXT_PUBLIC_*` variables in the frontend Vercel project. See [`frontend/.env.example`](frontend/.env.example).

## Storage rules

The browser uploads only to its own UID-scoped path. FastAPI verifies the Firebase ID token, checks that path against the verified UID, then reads the object through Firebase Admin.

```text
rules_version = '2';
service firebase.storage {
  match /b/{bucket}/o {
    match /documents/{uid}/{path=**} {
      allow create: if request.auth != null
                    && request.auth.uid == uid
                    && request.resource.size < 25 * 1024 * 1024
                    && request.resource.contentType.matches(
                      'application/pdf|application/vnd.openxmlformats-officedocument.wordprocessingml.document|text/plain|text/markdown|text/html'
                    );
      allow read, update, delete: if false;
    }
  }
}
```

Validate MIME type behavior for the browsers and document types used by your organization before enforcing these rules. The backend also validates the file extension and byte limit.

## Firebase Admin credentials

Create a service account with only the Firebase permissions TRACE needs. For local development, provide its JSON through `FIREBASE_CREDENTIALS_PATH` or `FIREBASE_CREDENTIALS_JSON` in `backend/.env`. For Vercel, store the full JSON in the backend project's server-only `FIREBASE_CREDENTIALS_JSON` secret. Never commit the file or expose it through a `NEXT_PUBLIC_*` variable.

Required backend settings:

```env
FIREBASE_PROJECT_ID=your-project-id
FIREBASE_STORAGE_BUCKET=your-project.firebasestorage.app
FIREBASE_STORAGE_PREFIX=documents
FIREBASE_CREDENTIALS_JSON=
```

## Authentication flow

Firebase Auth signs the user in in the browser and issues an ID token. The frontend sends that token as a Bearer token to `/api/v1/*`; FastAPI verifies it with Firebase Admin before serving protected endpoints. `/api/v1/firebase/auth/sync` also verifies the submitted ID token and assigns no privileged role based on client input. There is no client-controlled session cookie.

For local password-based demonstrations only, both backend `DEMO_MODE=true` with a non-empty private `SECRET_KEY` and `DEMO_LOGIN_PASSWORD`, and frontend `NEXT_PUBLIC_DEMO_MODE=true` must be explicitly enabled. Demo mode is disabled automatically on Vercel and in `ENVIRONMENT=production`.