import { initializeApp, getApps, getApp } from "firebase/app";
import {
  getAuth,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
  User as FirebaseUser,
} from "firebase/auth";
import {
  getFirestore,
  collection,
  doc,
  setDoc,
  getDoc,
  getDocs,
  onSnapshot,
  query,
  orderBy,
  limit,
  serverTimestamp,
  DocumentData,
  Unsubscribe,
} from "firebase/firestore";
import { getStorage, ref, uploadBytes, getDownloadURL } from "firebase/storage";

// Client-side Firebase Configuration
const firebaseConfig = {
  apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY || "your-web-api-key",
  authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN || "your-project.firebaseapp.com",
  projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID || "your-project-id",
  storageBucket: process.env.NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET || "your-project.firebasestorage.app",
  messagingSenderId: process.env.NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID || "your-sender-id",
  appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID || "your-app-id",
};

// Detect whether Firebase has been properly configured (vs still showing placeholders).
const PLACEHOLDER_RE = /^(your-|replace-|placeholder|__)/i;
export const isFirebaseConfigured = Object.entries(firebaseConfig).every(
  ([_key, value]) => {
    const v = (value ?? "").trim();
    return v.length > 0 && !PLACEHOLDER_RE.test(v);
  },
);

// Initialize Firebase (Singleton) — only create the app if configured.
let app: ReturnType<typeof initializeApp> | ReturnType<typeof getApp>;
if (getApps().length > 0) {
  app = getApp();
} else if (isFirebaseConfigured) {
  app = initializeApp(firebaseConfig);
} else {
  // Create a minimal stub app so imports don't crash, but guard all
  // runtime calls behind the isFirebaseConfigured flag.
  app = initializeApp(firebaseConfig, 'trace-unconfigured');
}

export const auth = getAuth(app);
export const db = getFirestore(app);
export const storage = getStorage(app);

// ---------------------------------------------------------------------------
// 1. Authentication & User Credentials
// ---------------------------------------------------------------------------

/**
 * Register a new user with Email & Password in Firebase Authentication.
 * Securely hashes password in Firebase Auth and stores profile in Firestore /users/{uid}.
 */
export async function registerWithFirebase(
  email: string,
  pass: string,
  fullName: string = "",
  role: string = "ANALYST"
) {
  if (!isFirebaseConfigured) {
    throw new Error("Firebase is not configured. Set the NEXT_PUBLIC_FIREBASE_* environment variables.");
  }
  const credential = await createUserWithEmailAndPassword(auth, email, pass);
  const user = credential.user;
  const idToken = await user.getIdToken();

  // Save profile to Firestore /users/{uid}
  await setDoc(doc(db, "users", user.uid), {
    uid: user.uid,
    email: user.email,
    full_name: fullName,
    role: role,
    created_at: serverTimestamp(),
    updated_at: serverTimestamp(),
  });

  return { user, idToken };
}

/**
 * Log in an existing user with Email & Password via Firebase Authentication.
 */
export async function loginWithFirebase(email: string, pass: string) {
  if (!isFirebaseConfigured) {
    throw new Error("Firebase is not configured. Set the NEXT_PUBLIC_FIREBASE_* environment variables.");
  }
  const credential = await signInWithEmailAndPassword(auth, email, pass);
  const user = credential.user;
  const idToken = await user.getIdToken();

  // Update last seen
  const userDoc = doc(db, "users", user.uid);
  await setDoc(userDoc, { updated_at: serverTimestamp() }, { merge: true });

  return { user, idToken };
}

/**
 * Log out of Firebase session.
 */
export async function logoutFirebase() {
  await signOut(auth);
}

/**
 * Listen to auth state changes (logged in / logged out).
 */
export function subscribeToAuth(callback: (user: FirebaseUser | null) => void): Unsubscribe {
  return onAuthStateChanged(auth, callback);
}

export interface UserProfile {
  uid: string;
  email: string;
  full_name: string;
  role: string;
  created_at?: any;
  updated_at?: any;
}

/**
 * Fetch a user's profile document from Firestore /users/{uid}.
 */
export async function getUserProfile(uid: string): Promise<UserProfile | null> {
  const snap = await getDoc(doc(db, 'users', uid));
  return snap.exists() ? (snap.data() as UserProfile) : null;
}

// ---------------------------------------------------------------------------
// 2. Policy Reports (Firestore + Cloud Storage)
// ---------------------------------------------------------------------------

export interface PolicyReport {
  id?: string;
  report_id: string;
  title: string;
  description?: string;
  status: string;
  risk_score: number;
  conflict_confidence: number;
  priority: string;
  findings?: any[];
  file_url?: string | null;
  created_by_uid?: string | null;
  created_at?: any;
  updated_at?: any;
}

/**
 * Real-time listener for Policy Reports stored in Firestore.
 */
export function subscribeToPolicyReports(
  callback: (reports: PolicyReport[]) => void,
  maxCount: number = 30
): Unsubscribe {
  const q = query(
    collection(db, "policy_reports"),
    orderBy("updated_at", "desc"),
    limit(maxCount)
  );

  return onSnapshot(q, (snapshot) => {
    const list: PolicyReport[] = [];
    snapshot.forEach((docSnap) => {
      list.push({ id: docSnap.id, ...(docSnap.data() as PolicyReport) });
    });
    callback(list);
  }, (err) => {
    console.warn("Firestore policy_reports subscription notice:", err);
  });
}

/**
 * Save or publish a policy report to Cloud Firestore.
 */
export async function savePolicyReportToFirestore(
  report: Omit<PolicyReport, "id">,
  reportId?: string
) {
  const id = reportId || report.report_id || `rep_${Date.now()}`;
  const ref = doc(db, "policy_reports", id);
  await setDoc(ref, {
    ...report,
    report_id: id,
    updated_at: serverTimestamp(),
  }, { merge: true });
  return id;
}

/**
 * Upload a policy report document (PDF/DOCX) to Firebase Cloud Storage.
 */
export async function uploadReportDocument(
  file: File,
  reportId: string
): Promise<string> {
  const fileRef = ref(storage, `policy_reports/${reportId}/${file.name}`);
  const snapshot = await uploadBytes(fileRef, file);
  const downloadUrl = await getDownloadURL(snapshot.ref);

  // Link file URL in Firestore
  await setDoc(doc(db, "policy_reports", reportId), {
    file_url: downloadUrl,
    updated_at: serverTimestamp(),
  }, { merge: true });

  return downloadUrl;
}

export async function uploadDocumentToStorage(
  file: File,
  storagePath: string,
  contentType = file.type || "application/octet-stream",
): Promise<void> {
  const fileRef = ref(storage, storagePath);
  await uploadBytes(fileRef, file, { contentType });
}

// ---------------------------------------------------------------------------
// 3. Neo4j Graph Data Storage & Real-time Synchronization
// ---------------------------------------------------------------------------

export interface GraphData {
  snapshot_id?: string;
  node_count?: number;
  edge_count?: number;
  nodes: Array<{
    id: string;
    label: string;
    type?: string;
    details?: string;
    [key: string]: any;
  }>;
  edges: Array<{
    id: string;
    source: string;
    target: string;
    label?: string;
    [key: string]: any;
  }>;
  updated_at?: any;
}

/**
 * Listen in real time to the latest Neo4j Graph snapshot synced to Firestore.
 */
export function subscribeToLiveGraph(callback: (data: GraphData | null) => void): Unsubscribe {
  return onSnapshot(doc(db, "graphs", "latest"), (docSnap) => {
    if (docSnap.exists()) {
      callback(docSnap.data() as GraphData);
    } else {
      callback(null);
    }
  }, (err) => {
    console.warn("Firestore graphs/latest subscription notice:", err);
  });
}

/**
 * Fetch a specific graph snapshot from Firestore.
 */
export async function fetchGraphSnapshotFromFirestore(snapshotId: string = "latest"): Promise<GraphData | null> {
  const docRef = snapshotId === "latest"
    ? doc(db, "graphs", "latest")
    : doc(db, "graph_snapshots", snapshotId);
  const snap = await getDoc(docRef);
  return snap.exists() ? (snap.data() as GraphData) : null;
}
