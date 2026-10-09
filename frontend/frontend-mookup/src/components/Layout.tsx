import {
  LayoutDashboard,
  Building2,
  Bot,
  BarChart3,
  Headphones,
  Megaphone,
  Phone,
  Settings,
  Users,
  ChevronDown,
  LogOut,
  Moon,
  Sun,
  Menu,
  X,
} from 'lucide-react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { ChangeEvent, KeyboardEvent, ReactNode, useEffect, useRef, useState } from 'react';
import { useIsMutating } from '@tanstack/react-query';
import { useAppStore } from '../stores/useAppStore';
import { useAuth } from '../contexts/AuthContext';
import { Button } from './ui/button';
import { Badge } from './ui/badge';
import { Avatar } from './ui/avatar';

const navItems = [
  { label: 'Dashboard', icon: LayoutDashboard, to: '/dashboard' },
  { label: 'Establishments', icon: Building2, to: '/establishments' },
  { label: 'Agents', icon: Bot, to: '/agents' },
  { label: 'Leads', icon: Users, to: '/leads' },
  { label: 'Campaigns', icon: Megaphone, to: '/campaigns' },
  { label: 'Calls', icon: Phone, to: '/calls' },
  { label: 'Handoffs', icon: Headphones, to: '/handoffs' },
  { label: 'Reports', icon: BarChart3, to: '/reports' },
  { label: 'Settings', icon: Settings, to: '/settings' },
];

const ThemeToggle = () => {
  const theme = useAppStore((state) => state.theme);
  const toggleTheme = useAppStore((state) => state.toggleTheme);
  const Icon = theme === 'dark' ? Sun : Moon;

  return (
    <Button
      variant="outline"
      onClick={toggleTheme}
      aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
      title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
      className="theme-toggle"
    >
      <Icon size={18} />
      <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
    </Button>
  );
};

const initialsFor = (nameOrEmail: string): string => {
  const parts = nameOrEmail
    .split(/[ @._-]+/)
    .filter(Boolean)
    .slice(0, 2);
  return (parts.map((part) => part[0]).join('') || 'U').toUpperCase();
};

const Header = ({ children }: { children: ReactNode }) => {
  const { user, currentEstablishment, logout } = useAuth();
  const displayName = user?.display_name || user?.full_name || user?.email || 'Signed-in user';

  return (
    <div className="topbar">
      <div className="topbar__stack">{children}</div>
      <div className="topbar__actions">
        <ThemeToggle />
        <div className="topbar__profile">
          <Avatar className="topbar__avatar">{initialsFor(displayName)}</Avatar>
          <div>
            <div className="topbar__name">{displayName}</div>
            <small>{currentEstablishment?.role || 'No establishment role'}</small>
          </div>
          <ChevronDown size={16} />
        </div>
        <Button variant="outline" onClick={logout} aria-label="Log out" title="Log out">
          <LogOut size={18} />
          <span>Log out</span>
        </Button>
      </div>
    </div>
  );
};

const Layout = () => {
  const location = useLocation();
  const { theme } = useAppStore();
  const { user, currentEstablishment, setCurrentEstablishment, refreshUser, isRefreshingAccess } = useAuth();
  const pendingWrites = useIsMutating() > 0;
  const accessBusy = pendingWrites || isRefreshingAccess;
  const [accessError, setAccessError] = useState<string | null>(null);
  const [isNavOpen, setIsNavOpen] = useState(false);
  const mounted = useRef(false);
  const navButtonRef = useRef<HTMLButtonElement>(null);
  const mainRef = useRef<HTMLElement>(null);
  const breadcrumbs = location.pathname
    .split('/')
    .filter(Boolean)
    .map((segment, index, segments) => {
      const path = `/${segments.slice(0, index + 1).join('/')}`;
      return (
        <span key={path} style={{ color: 'var(--muted)' }}>
          {index > 0 ? ' / ' : ''}
          <Link to={path} style={{ color: 'inherit' }}>
            {segment.replace('-', ' ')}
          </Link>
        </span>
      );
    });

  useEffect(() => {
    document.body.setAttribute('data-theme', theme);
  }, [theme]);

  // The protected layout remounts for tenant/role changes, closing page-owned media and drafts.
  useEffect(() => {
    mounted.current = true;
    const focusTimer = window.setTimeout(() => mainRef.current?.focus(), 0);
    return () => {
      mounted.current = false;
      window.clearTimeout(focusTimer);
    };
  }, []);

  const handleEstablishmentChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const select = event.currentTarget;
    const requested = user?.establishments.find((entry) => entry.establishment_id === select.value);
    if (accessBusy || !requested || requested.establishment_id === currentEstablishment?.establishment_id) return;
    select.focus();
    if (!window.confirm('Switch establishment? This opens the dashboard, discards unsaved page changes and closes local browser audio. It does not hang up provider calls.')) {
      select.value = currentEstablishment?.establishment_id ?? '';
      return;
    }
    setAccessError(null);
    if (!setCurrentEstablishment(requested)) {
      select.value = currentEstablishment?.establishment_id ?? '';
      setAccessError('Unable to switch. Wait for the current operation to finish and refresh access.');
    }
  };

  const handleRefreshAccess = async () => {
    if (accessBusy) return;
    setAccessError(null);
    try {
      await refreshUser();
    } catch {
      if (mounted.current) setAccessError('Access refresh failed. Your current selection has not changed. Try again.');
    }
  };

  const focusMainContent = () => {
    window.setTimeout(() => mainRef.current?.focus(), 0);
  };

  const handleRouteChoice = () => {
    setIsNavOpen(false);
    focusMainContent();
  };

  const handleShellKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape' && isNavOpen) {
      setIsNavOpen(false);
      window.setTimeout(() => navButtonRef.current?.focus(), 0);
    }
  };

  return (
    <div className="app-shell" onKeyDown={handleShellKeyDown}>
      <aside className="sidebar" data-nav-open={isNavOpen}>
        <div className="sidebar__brand">
          <h1>
            <div className="sidebar__logo" />
            Nova Voice Cloud
          </h1>
          <Button
            ref={navButtonRef}
            type="button"
            variant="outline"
            size="icon"
            className="nav-toggle"
            aria-label={isNavOpen ? 'Close navigation' : 'Open navigation'}
            aria-expanded={isNavOpen}
            aria-controls="primary-navigation"
            onClick={() => setIsNavOpen((open) => !open)}
          >
            {isNavOpen ? <X size={18} /> : <Menu size={18} />}
          </Button>
        </div>
        <nav id="primary-navigation" className="nav-section" aria-label="Primary navigation">
          {navItems.map(({ label, icon: Icon, to }) => (
            <NavLink
              key={to}
              to={to}
              onClick={handleRouteChoice}
              className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
            >
              <Icon size={18} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
      </aside>
      <section className="content-area">
        <Header>
          <div className="topbar__tenant">
            {user && user.establishments.length > 1 ? (
              <label className="topbar__label" htmlFor="active-establishment">Active establishment</label>
            ) : (
              <div className="topbar__label">Active establishment</div>
            )}
            <div className="topbar__establishment">
              {user && user.establishments.length > 1 ? (
                <select
                  id="active-establishment"
                  className="ui-input topbar__tenant-select"
                  value={currentEstablishment?.establishment_id ?? ''}
                  onChange={handleEstablishmentChange}
                  disabled={accessBusy}
                  aria-describedby={pendingWrites ? 'tenant-pending-write' : undefined}
                >
                  {user.establishments.map((entry) => (
                    <option key={entry.establishment_id} value={entry.establishment_id}>
                      {entry.establishment_name} ({entry.role})
                    </option>
                  ))}
                </select>
              ) : (
                <strong>{currentEstablishment?.establishment_name || 'No establishment selected'}</strong>
              )}
              {currentEstablishment?.role && (
                <Badge variant="outline">{currentEstablishment.role}</Badge>
              )}
              <Button type="button" variant="ghost" size="sm" onClick={handleRefreshAccess} disabled={accessBusy}>
                {isRefreshingAccess ? 'Refreshing access...' : 'Refresh access'}
              </Button>
            </div>
            {pendingWrites && <small id="tenant-pending-write" role="status">Wait for the current operation before changing access.</small>}
            {accessError && <small role="alert" style={{ color: 'var(--error)' }}>{accessError}</small>}
          </div>
          <div className="topbar__breadcrumbs">{breadcrumbs}</div>
        </Header>
        <main className="main-content" ref={mainRef} tabIndex={-1}>
          <Outlet />
        </main>
      </section>
    </div>
  );
};

export default Layout;
