import type { Metadata } from 'next';
import './globals.css';
import { AuthProvider } from '@/context/AuthContext';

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
      <body className='min-h-screen bg-background antialiased'>
        <AuthProvider>
          {children}
        </AuthProvider>
      </body>
    </html>
  );
}
