import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import './globals.css';
import { cn } from '@/lib/utils';
import { AuthProvider } from '@/context/AuthContext';
import { FirebaseSessionManager } from '@/context/FirebaseSessionManager';

const inter = Inter({ subsets: ['latin'] });

export const metadata: Metadata = {
  title: 'TRACE | Traceable Reasoning & Compliance Engine',
  description: 'Enterprise legal and compliance intelligence platform.',
  icons: {
    icon: '/trace-logo.png',
    apple: '/trace-logo.png',
  },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang='en'>
      <body className={cn(inter.className, 'min-h-screen bg-background antialiased')}>
        <AuthProvider>
          <FirebaseSessionManager />
          {children}
        </AuthProvider>
      </body>
    </html>
  );
}
