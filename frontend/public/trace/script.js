
// ==========================================
// LOGIN & CREDENTIALS CREATION HANDLER
// ==========================================
document.addEventListener('DOMContentLoaded', () => {
  const loginBtn = document.getElementById('login-btn');
  const signupBtn = document.getElementById('signup-btn');
  const loginPage = document.getElementById('login-page');
  const appShell = document.getElementById('app-shell');
  const loginEmail = document.getElementById('login-email');
  const loginPassword = document.getElementById('login-password');
  const signupName = document.getElementById('signup-name');
  const signupEmail = document.getElementById('signup-email');
  const signupRole = document.getElementById('signup-role');
  const signupPassword = document.getElementById('signup-password');
  const signupConfirm = document.getElementById('signup-confirm');
  const logoutBtn = document.getElementById('logout-btn');

  const tabSignIn = document.getElementById('tab-btn-signin');
  const tabSignUp = document.getElementById('tab-btn-signup');
  const signinForm = document.getElementById('signin-form');
  const signupForm = document.getElementById('signup-form');
  const authAlert = document.getElementById('auth-alert');
  const switchToSignup = document.getElementById('switch-to-signup');
  const switchToSignin = document.getElementById('switch-to-signin');

  function showAuthAlert(msg, isError = true) {
    if (!authAlert) return;
    authAlert.className = isError
      ? 'mb-4 p-3 rounded-lg font-body-sm text-body-sm flex items-start gap-2 bg-error-container/60 text-error border border-error/20'
      : 'mb-4 p-3 rounded-lg font-body-sm text-body-sm flex items-start gap-2 bg-primary-container/20 text-primary border border-primary/20';
    const icon = isError ? 'error' : 'check_circle';
    authAlert.innerHTML = `<span class="material-symbols-outlined text-[18px] shrink-0">${icon}</span><span>${msg}</span>`;
    authAlert.classList.remove('hidden');
  }

  function clearAuthAlert() {
    if (authAlert) {
      authAlert.innerHTML = '';
      authAlert.classList.add('hidden');
    }
  }

  function setTab(tab) {
    clearAuthAlert();
    if (tab === 'signin') {
      tabSignIn?.classList.add('text-primary', 'font-semibold', 'border-primary');
      tabSignIn?.classList.remove('text-on-surface-variant', 'border-transparent');
      tabSignUp?.classList.remove('text-primary', 'font-semibold', 'border-primary');
      tabSignUp?.classList.add('text-on-surface-variant', 'border-transparent');
      signinForm?.classList.remove('hidden');
      signupForm?.classList.add('hidden');
    } else {
      tabSignUp?.classList.add('text-primary', 'font-semibold', 'border-primary');
      tabSignUp?.classList.remove('text-on-surface-variant', 'border-transparent');
      tabSignIn?.classList.remove('text-primary', 'font-semibold', 'border-primary');
      tabSignIn?.classList.add('text-on-surface-variant', 'border-transparent');
      signupForm?.classList.remove('hidden');
      signinForm?.classList.add('hidden');
    }
  }

  tabSignIn?.addEventListener('click', () => setTab('signin'));
  tabSignUp?.addEventListener('click', () => setTab('signup'));
  switchToSignup?.addEventListener('click', () => setTab('signup'));
  switchToSignin?.addEventListener('click', () => setTab('signin'));

  function updateProfileDisplay(user) {
    if (!user) return;
    const name = user.full_name || user.email?.split('@')[0] || 'User';
    let role = 'Compliance Analyst';
    if (user.role === 'COMPLIANCE_OFFICER') role = 'Compliance Officer';
    else if (user.role === 'LEGAL_COUNSEL') role = 'Legal Counsel';
    else if (user.role === 'ADMIN') role = 'System Administrator';
    else if (user.role) role = user.role;

    const headerName = document.getElementById('header-user-name');
    const headerRole = document.getElementById('header-user-role');
    const dropName = document.getElementById('dropdown-user-name');
    const dropEmail = document.getElementById('dropdown-user-email');
    if (headerName) headerName.textContent = name;
    if (headerRole) headerRole.textContent = role;
    if (dropName) dropName.textContent = name;
    if (dropEmail) dropEmail.textContent = user.email || '';
  }

  // Restore saved user if already logged in
  try {
    const savedUser = JSON.parse(window.localStorage.getItem('trace_current_user') || 'null');
    if (savedUser) updateProfileDisplay(savedUser);
  } catch (_) { }

  function completeLogin() {
    if (!loginPage || !appShell) return;
    loginPage.style.opacity = '0';
    loginPage.style.transition = 'opacity 0.3s ease';
    setTimeout(() => {
      loginPage.style.display = 'none';
      appShell.style.display = 'block';
    }, 300);
  }

  async function performLogin() {
    if (!loginPage || !appShell) return;
    clearAuthAlert();
    const email = loginEmail?.value?.trim();
    const password = loginPassword?.value;
    if (!email || !password) {
      showAuthAlert('Please enter both email and password.', true);
      return;
    }

    if (loginBtn) {
      loginBtn.setAttribute('disabled', 'true');
      loginBtn.innerHTML = '<span class="material-symbols-outlined text-[18px] animate-spin">progress_activity</span><span>Signing In...</span>';
    }

    try {
      if (window.traceLogin) {
        const res = await window.traceLogin(email, password);
        if (res && res.user) updateProfileDisplay(res.user);
      }
      completeLogin();
    } catch (err) {
      showAuthAlert(err.message || 'Incorrect email or password. Please try again.', true);
    } finally {
      if (loginBtn) {
        loginBtn.removeAttribute('disabled');
        loginBtn.innerHTML = '<span>Sign In to TRACE</span>';
      }
    }
  }

  async function performRegister() {
    if (!loginPage || !appShell) return;
    clearAuthAlert();
    const name = signupName?.value?.trim();
    const email = signupEmail?.value?.trim();
    const role = signupRole?.value || 'ANALYST';
    const password = signupPassword?.value;
    const confirm = signupConfirm?.value;

    if (!name || !email || !password) {
      showAuthAlert('Please fill in all required fields.', true);
      return;
    }
    if (!email.includes('@') || !email.includes('.')) {
      showAuthAlert('Please enter a valid email address.', true);
      return;
    }
    if (password.length < 6) {
      showAuthAlert('Password must be at least 6 characters.', true);
      return;
    }
    if (password !== confirm) {
      showAuthAlert('Passwords do not match. Please verify.', true);
      return;
    }

    if (signupBtn) {
      signupBtn.setAttribute('disabled', 'true');
      signupBtn.innerHTML = '<span class="material-symbols-outlined text-[18px] animate-spin">progress_activity</span><span>Creating Account...</span>';
    }

    try {
      if (window.traceRegister) {
        const res = await window.traceRegister(name, email, role, password);
        if (res && res.user) updateProfileDisplay(res.user);
      }
      showAuthAlert('Account created successfully! Opening workspace...', false);
      setTimeout(() => {
        completeLogin();
      }, 600);
    } catch (err) {
      showAuthAlert(err.message || 'Registration failed. Please try again.', true);
    } finally {
      if (signupBtn) {
        signupBtn.removeAttribute('disabled');
        signupBtn.innerHTML = '<span>Create Account &amp; Log In</span>';
      }
    }
  }

  if (loginBtn) loginBtn.addEventListener('click', performLogin);
  if (signupBtn) signupBtn.addEventListener('click', performRegister);

  // Submit on Enter key
  [loginEmail, loginPassword].forEach(input => {
    input?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        performLogin();
      }
    });
  });

  [signupName, signupEmail, signupPassword, signupConfirm].forEach(input => {
    input?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        performRegister();
      }
    });
  });

  // Logout button handler
  if (logoutBtn) {
    logoutBtn.addEventListener('click', (e) => {
      e.preventDefault();
      window.localStorage.removeItem('trace_token');
      const profileDrop = document.getElementById('profile-dropdown');
      if (profileDrop) profileDrop.classList.add('hidden');
      if (appShell) appShell.style.display = 'none';
      if (loginPage) {
        loginPage.style.display = 'flex';
        loginPage.style.opacity = '1';
        setTab('signin');
        clearAuthAlert();
      }
    });
  }

  // Next.js routes load this SPA in a frame. Deep links pass a view and an
  // authenticated session so the design remains navigable without forcing
  // users through the mock sign-in screen on every route.
  const initialParams = new URLSearchParams(window.location.search);
  if (initialParams.get('session') === '1') {
    if (loginPage) loginPage.style.display = 'none';
    if (appShell) appShell.style.display = 'block';
    window.setTimeout(() => {
      const view = initialParams.get('view') || 'dashboard';
      const nav = Array.from(document.querySelectorAll('aside nav a[data-path]'))
        .find(link => link.getAttribute('data-path') === view);
      if (nav) nav.click();
      const finding = initialParams.get('finding');
      if (finding) {
        window.setTimeout(() => {
          if (typeof openFindingDetail === 'function') openFindingDetail(finding);
        }, 0);
      }
    }, 0);
  }
});

// ==========================================
// FINDINGS: Open / Close Detail View
// ==========================================
function openFindingDetail(findingId) {
  const listView = document.getElementById('findings-list-view');
  const detailView = document.getElementById('finding-detail-view');
  if (listView) listView.style.display = 'none';
  if (detailView) detailView.style.display = 'flex';
  // Scroll to top of findings section
  const section = document.getElementById('section-findings');
  if (section) section.scrollTop = 0;
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function closeFindingDetail() {
  const listView = document.getElementById('findings-list-view');
  const detailView = document.getElementById('finding-detail-view');
  if (detailView) detailView.style.display = 'none';
  if (listView) listView.style.display = 'block';
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ==========================================
// TRACE: Insert suggested prompt into input
// ==========================================
function insertPrompt(btn) {
  const input = document.getElementById('trace-input');
  if (input) {
    input.value = btn.textContent.trim();
    input.focus();
  }
}

function updateCalendarEventMarquees() {
  document.querySelectorAll('.calendar-event-viewport').forEach(viewport => {
    const text = viewport.querySelector('.calendar-event-text');
    if (!text || viewport.clientWidth === 0) return;

    text.classList.remove('is-overflowing');
    text.style.removeProperty('--calendar-marquee-distance');
    text.style.removeProperty('--calendar-marquee-duration');

    const overflow = text.scrollWidth - viewport.clientWidth;
    if (overflow > 0) {
      text.style.setProperty('--calendar-marquee-distance', `${overflow}px`);
      text.style.setProperty('--calendar-marquee-duration', `${Math.max(6, overflow / 16)}s`);
      text.classList.add('is-overflowing');
    }
  });
}

window.addEventListener('resize', updateCalendarEventMarquees);


document.addEventListener('DOMContentLoaded', () => {
  const navLinks = document.querySelectorAll('a[data-path]');
  const sidebarLinks = document.querySelectorAll('aside nav a[data-path]');
  const sections = document.querySelectorAll('main[id^="section-"]');
  const appShell = document.getElementById('app-shell');
  const mobileMenuButton = document.getElementById('mobile-menu-btn');
  const mobileNavBackdrop = document.getElementById('mobile-nav-backdrop');

  const closeMobileNav = () => {
    appShell?.classList.remove('mobile-nav-open');
    mobileMenuButton?.setAttribute('aria-expanded', 'false');
    mobileMenuButton?.setAttribute('aria-label', 'Open navigation menu');
  };

  mobileMenuButton?.addEventListener('click', () => {
    const isOpen = appShell?.classList.toggle('mobile-nav-open') ?? false;
    mobileMenuButton.setAttribute('aria-expanded', String(isOpen));
    mobileMenuButton.setAttribute('aria-label', isOpen ? 'Close navigation menu' : 'Open navigation menu');
  });
  mobileNavBackdrop?.addEventListener('click', closeMobileNav);
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeMobileNav();
  });

  navLinks.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const targetPath = link.getAttribute('data-path');
      if (!targetPath) return;

      // If target path doesn't have a corresponding section, fallback to dashboard
      const targetSection = document.getElementById('section-' + targetPath) || document.getElementById('section-dashboard');

      // Hide all sections
      sections.forEach(sec => sec.style.display = 'none');

      // Show target section
      if (targetSection) {
        targetSection.style.display = 'block';
        if (targetPath === 'deadlines') {
          window.requestAnimationFrame(updateCalendarEventMarquees);
        }
        // Fail-safe alignment check: ensure content is never tucked under the 260px sidebar
        if (window.innerWidth >= 1024) {
          let p = targetSection.parentElement;
          let hasPl = false;
          while (p && p !== document.body) {
            if (p.classList && p.classList.contains('pl-[260px]')) { hasPl = true; break; }
            p = p.parentElement;
          }
          if (!hasPl) {
            targetSection.style.marginLeft = '260px';
            targetSection.style.width = 'calc(100vw - 260px)';
          } else {
            targetSection.style.marginLeft = '';
            targetSection.style.width = '';
          }
        }
      }

      // If navigating away from findings, reset to list view
      if (targetPath !== 'findings') {
        const listView = document.getElementById('findings-list-view');
        const detailView = document.getElementById('finding-detail-view');
        if (detailView) detailView.style.display = 'none';
        if (listView) listView.style.display = 'block';
      }

      // Update sidebar active link styles
      sidebarLinks.forEach(nav => {
        const navPath = nav.getAttribute('data-path');
        if (navPath === targetPath) {
          nav.setAttribute('aria-current', 'page');
          nav.classList.remove('text-on-surface-variant', 'hover:bg-surface-container-high', 'hover:text-on-surface');
          nav.classList.add('bg-secondary-container', 'text-primary', 'font-semibold', 'border-l-[3px]', 'border-primary');
        } else {
          nav.removeAttribute('aria-current');
          nav.classList.remove('bg-secondary-container', 'text-primary', 'font-semibold', 'border-l-[3px]', 'border-primary');
          nav.classList.add('text-on-surface-variant', 'hover:bg-surface-container-high', 'hover:text-on-surface');
        }
      });

      // Close dropdowns if open
      const notifDrop = document.getElementById('notifications-dropdown');
      const profileDrop = document.getElementById('profile-dropdown');
      if (notifDrop) notifDrop.classList.add('hidden');
      if (profileDrop) profileDrop.classList.add('hidden');

      if (window.innerWidth < 1024 && link.closest('aside')) closeMobileNav();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });
});


// ==========================================
// Script from dashboard
// ==========================================
// Scatter Plot Inspector interactive state update
function selectContractPoint(name, impact, score, level, issue, deadline, team) {
  const inspector = document.getElementById('scatter-inspector');
  const nameEl = document.getElementById('inspector-name');
  const levelEl = document.getElementById('inspector-level');
  const impactEl = document.getElementById('inspector-impact');
  const issueEl = document.getElementById('inspector-issue');
  const deadlineEl = document.getElementById('inspector-deadline');
  const teamEl = document.getElementById('inspector-team');
  const iconContainer = document.getElementById('inspector-badge-icon');

  if (!nameEl) return;

  nameEl.innerText = name;
  impactEl.innerText = impact;
  issueEl.innerText = issue;
  deadlineEl.innerText = deadline;
  teamEl.innerText = team;

  // Update badge aesthetics according to severity
  if (level === 'CRITICAL') {
    levelEl.className = "font-code-sm text-code-sm px-2 py-0.5 rounded-full bg-error-container text-error font-semibold";
    levelEl.innerText = "CRITICAL • Score " + score + "/100";
    iconContainer.className = "w-10 h-10 rounded-lg bg-error-container text-error flex items-center justify-center shrink-0";
  } else if (level === 'HIGH') {
    levelEl.className = "font-code-sm text-code-sm px-2 py-0.5 rounded-full bg-surface-container-highest text-on-surface-variant font-semibold";
    levelEl.innerText = "HIGH RISK • Score " + score + "/100";
    iconContainer.className = "w-10 h-10 rounded-lg bg-secondary-container text-primary flex items-center justify-center shrink-0";
  } else if (level === 'MEDIUM') {
    levelEl.className = "font-code-sm text-code-sm px-2 py-0.5 rounded-full bg-surface-container text-outline font-semibold";
    levelEl.innerText = "MEDIUM • Score " + score + "/100";
    iconContainer.className = "w-10 h-10 rounded-lg bg-surface-container-high text-on-surface-variant flex items-center justify-center shrink-0";
  } else {
    levelEl.className = "font-code-sm text-code-sm px-2 py-0.5 rounded-full bg-secondary-container text-primary font-semibold";
    levelEl.innerText = "LOW • Score " + score + "/100";
    iconContainer.className = "w-10 h-10 rounded-lg bg-secondary-fixed text-primary flex items-center justify-center shrink-0";
  }

  // Flash feedback
  inspector.classList.add('ring-2', 'ring-primary-container');
  setTimeout(() => {
    inspector.classList.remove('ring-2', 'ring-primary-container');
  }, 400);
}

// Filter Scatter nodes
function filterScatter(category, btn) {
  // Toggle button pills styling
  const container = document.getElementById('scatter-filter-container');
  if (container) {
    const buttons = container.querySelectorAll('button');
    buttons.forEach(b => {
      b.className = "px-2.5 py-1 rounded hover:text-on-surface transition-colors";
    });
    btn.className = "px-2.5 py-1 rounded font-semibold bg-surface-container-lowest text-primary shadow-xs";
  }

  const allNodes = document.querySelectorAll('#section-dashboard .scatter-node');
  allNodes.forEach(node => {
    if (category === 'all' || node.classList.contains(category)) {
      node.style.display = 'inline';
      node.style.opacity = '1';
      node.style.pointerEvents = 'auto';
    } else {
      node.style.display = 'none';
    }
  });
}

// Ensure dashboard scatter nodes are explicitly visible and interactive on load
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('#section-dashboard .scatter-node').forEach(node => {
    node.style.opacity = '1';
    node.style.display = 'inline';
    node.style.pointerEvents = 'auto';
  });
});

// Interactive Alert micro-actions
function handleNotifyAlert(btn) {
  btn.innerHTML = '<span class="material-symbols-outlined text-[15px]">done</span> Sent!';
  btn.disabled = true;
  btn.classList.add('opacity-75');
}

function handleEscalateAlert(btn) {
  btn.innerHTML = '<span class="material-symbols-outlined text-[15px]">done_all</span> Escalated to VP';
  btn.disabled = true;
  btn.classList.add('opacity-80');
}

// Sync Policies click reaction (Enhanced)
const syncBtn = document.getElementById('sync-policies-btn');
const syncBadge = document.getElementById('sync-badge');
if (syncBtn && syncBadge) {
  syncBtn.addEventListener('click', async () => {
    syncBadge.classList.remove('hidden');
    syncBadge.innerText = 'Syncing 14 policies...';
    const syncIcon = syncBtn.querySelector('.material-symbols-outlined');
    if (syncIcon) syncIcon.classList.add('animate-spin');

    // Refresh live data if available
    if (typeof window.loadLiveData === 'function') {
      try { await window.loadLiveData(); } catch (e) { /* ignore */ }
    }

    setTimeout(() => {
      if (syncIcon) syncIcon.classList.remove('animate-spin');
      syncBadge.innerText = 'Up to date (Just now)';
      if (typeof showTraceToast === 'function') {
        showTraceToast(
          'Enterprise Policies Synchronized',
          'Successfully synchronized 14 policies across CERT-In, DPDP Act 2023, ISO 27001, and IT Security Baseline.',
          'sync'
        );
      }
    }, 1200);
  });
}

// Upload Modal logic
const modal = document.getElementById('upload-modal');
const openModalBtn = document.getElementById('open-upload-modal-btn');
const closeModalBtn = document.getElementById('close-modal-btn');
const cancelModalBtn = document.getElementById('cancel-modal-btn');
const startSimulateBtn = document.getElementById('start-simulate-upload-btn');
const pipelineStatus = document.getElementById('pipeline-status');

function openModal() {
  modal.classList.remove('hidden');
  modal.classList.add('flex');
}

function closeModal() {
  modal.classList.add('hidden');
  modal.classList.remove('flex');
  if (pipelineStatus) {
    pipelineStatus.classList.add('hidden');
    pipelineStatus.classList.remove('flex');
  }
  if (startSimulateBtn) {
    startSimulateBtn.disabled = false;
    startSimulateBtn.innerText = 'Simulate Upload: "Global Alpha MSA.pdf"';
  }
}

if (openModalBtn) openModalBtn.addEventListener('click', openModal);
if (closeModalBtn) closeModalBtn.addEventListener('click', closeModal);
if (cancelModalBtn) cancelModalBtn.addEventListener('click', closeModal);

// Simulation Pipeline
if (startSimulateBtn) {
  startSimulateBtn.addEventListener('click', () => {
    startSimulateBtn.disabled = true;
    startSimulateBtn.innerText = 'Processing Contract...';
    pipelineStatus.classList.remove('hidden');
    pipelineStatus.classList.add('flex');

    // Step 1 done after 800ms
    setTimeout(() => {
      const s1Icon = document.getElementById('icon-step-1');
      const s1Badge = document.getElementById('badge-step-1');
      if (s1Icon) { s1Icon.innerText = 'check_circle'; s1Icon.className = 'material-symbols-outlined text-[18px] text-primary'; }
      if (s1Badge) { s1Badge.innerText = '18 clauses extracted'; s1Badge.className = 'font-code-sm text-code-sm text-primary font-semibold'; }

      const s2 = document.getElementById('step-2');
      const s2Icon = document.getElementById('icon-step-2');
      const s2Badge = document.getElementById('badge-step-2');
      if (s2) s2.classList.remove('opacity-50');
      if (s2Icon) { s2Icon.innerText = 'hourglass_top'; s2Icon.className = 'material-symbols-outlined text-[18px] text-primary'; }
      if (s2Badge) { s2Badge.innerText = 'Matching...'; }
    }, 900);

    // Step 2 done after 1800ms
    setTimeout(() => {
      const s2Icon = document.getElementById('icon-step-2');
      const s2Badge = document.getElementById('badge-step-2');
      if (s2Icon) { s2Icon.innerText = 'check_circle'; s2Icon.className = 'material-symbols-outlined text-[18px] text-primary'; }
      if (s2Badge) { s2Badge.innerText = '2 Policies linked, 1 Mismatch'; s2Badge.className = 'font-code-sm text-code-sm text-error font-semibold'; }

      const s3 = document.getElementById('step-3');
      const s3Icon = document.getElementById('icon-step-3');
      const s3Badge = document.getElementById('badge-step-3');
      if (s3) s3.classList.remove('opacity-50');
      if (s3Icon) { s3Icon.innerText = 'hourglass_top'; s3Icon.className = 'material-symbols-outlined text-[18px] text-primary'; }
      if (s3Badge) { s3Badge.innerText = 'Recalculating...'; }
    }, 1900);

    // Step 3 done after 2800ms
    setTimeout(() => {
      const s3Icon = document.getElementById('icon-step-3');
      const s3Badge = document.getElementById('badge-step-3');
      if (s3Icon) { s3Icon.innerText = 'check_circle'; s3Icon.className = 'material-symbols-outlined text-[18px] text-primary'; }
      if (s3Badge) { s3Badge.innerText = 'Risk Score: 74/100'; s3Badge.className = 'font-code-sm text-code-sm text-primary font-semibold'; }
      startSimulateBtn.innerText = 'Ingestion Complete (Added to Portfolio)';

      setTimeout(() => {
        closeModal();
      }, 1200);
    }, 2900);
  });
}

// ==========================================
// Script from knowledge-graph
// ==========================================
(function initGraphCanvas() {
  const container = document.getElementById('knowledge-graph-svg');
  if (!container) return;

  const btnZoomIn = document.getElementById('btn-zoom-in');
  const btnZoomOut = document.getElementById('btn-zoom-out');
  const btnFit = document.getElementById('btn-fit');
  const btnPhysics = document.getElementById('btn-physics');

  async function loadGraph() {
    try {
      const apiBase = new URLSearchParams(window.location.search).get('api') || '/api/v1';
      const response = await fetch(`${apiBase}/graph`);
      const data = await response.json();
      
      container.innerHTML = '';
      
      const elements = [];
      if (data.nodes) {
        data.nodes.forEach(node => {
          elements.push({
            data: { id: node.id, label: node.label, type: node.type }
          });
        });
      }
      if (data.edges) {
        data.edges.forEach(edge => {
          elements.push({
            data: { id: edge.id, source: edge.source, target: edge.target, label: edge.label }
          });
        });
      }
      
      const cy = cytoscape({
        container: container,
        elements: elements,
        style: [
          {
            selector: 'node',
            style: {
              'background-color': '#64748b',
              'label': 'data(label)',
              'color': '#fff',
              'text-valign': 'center',
              'text-halign': 'center',
              'font-size': '10px',
              'width': '60px',
              'height': '60px',
              'text-wrap': 'wrap',
              'text-max-width': '50px'
            }
          },
          {
            selector: 'node[type="document"]',
            style: { 'background-color': '#2563eb' }
          },
          {
            selector: 'node[type="regulation"]',
            style: { 'background-color': '#8b5cf6' }
          },
          {
            selector: 'node[type="obligation"]',
            style: { 'background-color': '#10b981' }
          },
          {
            selector: 'node[type="finding"]',
            style: { 'background-color': '#f43f5e' }
          },
          {
            selector: 'edge',
            style: {
              'width': 2,
              'line-color': '#9CA3AF',
              'target-arrow-color': '#9CA3AF',
              'target-arrow-shape': 'triangle',
              'curve-style': 'bezier',
              'label': 'data(label)',
              'font-size': '8px',
              'text-rotation': 'autorotate',
              'text-margin-y': -10
            }
          }
        ],
        layout: {
          name: 'cose',
          padding: 30,
          nodeRepulsion: 400000,
          idealEdgeLength: 100,
          edgeElasticity: 100,
          nestingFactor: 5,
          gravity: 250,
          numIter: 1000,
          initialTemp: 200,
          coolingFactor: 0.95,
          minTemp: 1.0
        }
      });
      
      btnZoomIn?.addEventListener('click', () => {
        cy.zoom(cy.zoom() + 0.15);
      });

      btnZoomOut?.addEventListener('click', () => {
        cy.zoom(cy.zoom() - 0.15);
      });

      btnFit?.addEventListener('click', () => {
        cy.fit();
      });

      let isPhysicsOn = true;
      btnPhysics?.addEventListener('click', () => {
        isPhysicsOn = !isPhysicsOn;
        if (isPhysicsOn) {
          btnPhysics.classList.add('bg-secondary-container', 'text-primary');
          btnPhysics.classList.remove('bg-surface-container', 'text-on-surface-variant');
          cy.layout({ name: 'cose' }).run();
        } else {
          btnPhysics.classList.remove('bg-secondary-container', 'text-primary');
          btnPhysics.classList.add('bg-surface-container', 'text-on-surface-variant');
        }
      });
    } catch (err) {
      console.error('Failed to load knowledge graph', err);
    }
  }

  // Ensure Cytoscape is loaded
  if (typeof cytoscape !== 'undefined') {
    loadGraph();
  } else {
    window.addEventListener('load', loadGraph);
  }
})();

// ==========================================
// Script from risk-intelligence
// ==========================================
// Contract Database for Interactive Selection (All 11 Contracts Mapped)
const contractData = {
  'Customer A': {
    shortName: 'Customer A',
    name: 'Customer A Enterprise Agreement',
    clause: 'Security Reporting Requirement Mismatch',
    riskScore: '88 / 100',
    scoreNum: 88,
    tag: 'CRITICAL RISK',
    tier: 'critical',
    impact: '$2.4M ARR exposure • Tier 1',
    contractSnippet: '“Security incidents or suspected data breaches must be formally reported to the Client Security Team <span class="bg-error-container text-error not-italic font-bold px-1 rounded">within 4 hours</span> of initial discovery.”',
    policySnippet: '“All verified security incidents and vulnerability tickets should normally be communicated to impacted stakeholders <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">within 24 hours</span>.”',
    rawClauseText: '“Security incidents or suspected data breaches must be formally reported to the Client Security Team within 4 hours of initial discovery.”',
    mismatchDelta: 'Potential 20-Hour Obligation Gap',
    contractOwner: 'Security Operations',
    sla: '4 Hours',
    baseline: '24 Hours',
    deadline: '2h remaining',
    finding: 'FIND-1024',
    findingDoc: '• Customer A Enterprise MSA v3.2',
    section: 'Sec 3.2',
    sectionMeta: 'Section 3.2 • Page 14, Line 228',
    enforceability: 'Explicit SLA',
    penalty: 'Penalty: Liquidated Damages',
    penaltyFull: 'Liquidated Damages ($120k cap)',
    scoreText: 'Unacceptable Exposure',
    urgency: '90%',
    urgencyMeta: 'Strict time constraint: < 2h SLA remaining',
    deltaRate: '85%',
    deltaMeta: '20-hour gap between signed contract & playbook',
    revenueExposure: '80%',
    revenueMeta: 'Tier 1 Strategic Enterprise Client ($2.4M ARR)',
    opsExposure: '75%',
    opsMeta: 'SecOps response pipeline requires manual triage',
    ackVal: '0% (Unacknowledged)',
    ackBar: '4%',
    ackMeta: 'SecOps desk has not marked ticket receipt in last 4 hours',
    cx: 872,
    cy: 60,
    reasoning: {
      step1: 'Sec 3.2 MSA',
      step2: 'Breach Notice',
      step3: 'Internal v4.1',
      step4Delta: '20h Delta',
      step4Desc: 'Severe Mismatch',
      step5Sla: '4-Hour SLA',
      step5Desc: 'Tight Window',
      step6Owner: 'SecOps Team',
      step6Status: 'Unacknowledged',
      step7Score: '88',
      step7Tag: 'CRITICAL RISK',
      step7Level: 'Level 1 Escalation'
    },
    cascade: {
      stage1: '4-hour window lapses without dispatch.',
      stage2: 'Immediate breach of Customer A MSA §3.2.',
      stage3: 'Customer notified at 24h mark instead.',
      stage4: 'Eligible for up to $120k penalty credits.',
      stage5: 'Customer General Counsel dispute filing.'
    }
  },
  'Customer E': {
    shortName: 'Customer E',
    name: 'Customer E Master SaaS Contract',
    clause: 'EU Data Sovereignty & Storage Jurisdiction',
    riskScore: '82 / 100',
    scoreNum: 82,
    tag: 'CRITICAL RISK',
    tier: 'critical',
    impact: '$1.8M ARR exposure • Financial Services',
    contractSnippet: '“Customer PII and financial transaction metadata shall <span class="bg-error-container text-error not-italic font-bold px-1 rounded">exclusively reside within Frankfurt AWS clusters</span> without external replication.”',
    policySnippet: '“Multi-region asynchronous backup mirroring automatically replicates database snapshots to <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">Ireland and Virginia regions</span>.”',
    rawClauseText: '“Customer PII and financial transaction metadata shall exclusively reside within Frankfurt AWS data clusters without external replication.”',
    mismatchDelta: 'Direct GDPR Cross-Border Violation',
    contractOwner: 'Infrastructure & SecOps',
    sla: 'Frankfurt Only',
    baseline: 'Multi-Region AWS',
    deadline: 'Immediate SLA Audit',
    finding: 'FIND-1025',
    findingDoc: '• Customer E Master SaaS Contract v2.1',
    section: 'Sec 8.4',
    sectionMeta: 'Section 8.4 • Page 29, Line 412',
    enforceability: 'EU GDPR Addendum',
    penalty: 'Penalty: Injunction & Audit Breach',
    penaltyFull: 'Statutory Fines up to 4% Global Turnover & Injunction',
    scoreText: 'Severe Regulatory Threat',
    urgency: '88%',
    urgencyMeta: 'Active database replication syncing to US regions',
    deltaRate: '80%',
    deltaMeta: 'Direct cross-border geo-fencing policy divergence',
    revenueExposure: '75%',
    revenueMeta: 'Tier 1 Global Banking Partner ($1.8M ARR)',
    opsExposure: '70%',
    opsMeta: 'DR mirror requires immediate snapshot fencing',
    ackVal: '10% (Triage Begun)',
    ackBar: '10%',
    ackMeta: 'Infra team flagged ticket 18 mins ago',
    cx: 828,
    cy: 80,
    reasoning: {
      step1: 'Sec 8.4 DPA',
      step2: 'Sovereignty',
      step3: 'Multi-Region AWS',
      step4Delta: 'US Geo Split',
      step4Desc: 'GDPR Breach',
      step5Sla: 'Frankfurt Only',
      step5Desc: 'Fenced Cloud',
      step6Owner: 'Infra & SecOps',
      step6Status: 'Triage In-Progress',
      step7Score: '82',
      step7Tag: 'CRITICAL RISK',
      step7Level: 'Regulatory Tier 1'
    },
    cascade: {
      stage1: 'Snapshot mirrored to US East cluster.',
      stage2: 'Article 44 GDPR cross-border transfer violation.',
      stage3: 'Hessen Data Protection Authority notification required.',
      stage4: 'Contractual right to terminate for cause immediately.',
      stage5: 'Enterprise customer churn & audit sanction.'
    }
  },
  'Vendor X': {
    shortName: 'Vendor X',
    name: 'Vendor X SLA & Processing Addendum',
    clause: 'Sub-processor Notification Window Deficit',
    riskScore: '71 / 100',
    scoreNum: 71,
    tag: 'HIGH RISK',
    tier: 'high',
    impact: '$620k Annual Spend • Critical Infrastructure',
    contractSnippet: '“Vendor must deliver <span class="bg-error-container text-error not-italic font-bold px-1 rounded">60 calendar days written notice</span> prior to onboarding any auxiliary sub-processor handling customer data.”',
    policySnippet: '“Corporate vendor governance guidelines require minimum <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">30 calendar days review cadence</span> for secondary vendors.”',
    rawClauseText: '“Vendor must deliver 60 calendar days written notice prior to onboarding any auxiliary sub-processor handling customer data.”',
    mismatchDelta: '30-Day Notice Deficit',
    contractOwner: 'Procurement & Legal',
    sla: '60 Days Notice',
    baseline: '30 Days Standard',
    deadline: '5 days remaining',
    finding: 'FIND-1026',
    findingDoc: '• Vendor X Processing Addendum v1.9',
    section: 'Sec 5.2',
    sectionMeta: 'Section 5.2 • Page 11, Line 84',
    enforceability: 'Binding DPA',
    penalty: 'Penalty: Material Contract Default',
    penaltyFull: 'Customer Right to Block Vendor & Terminate',
    scoreText: 'Elevated Operational Gap',
    urgency: '68%',
    urgencyMeta: 'Auxiliary analytics sub-processor onboarding planned in 35 days',
    deltaRate: '65%',
    deltaMeta: '30-day deficit between contractual requirement & internal SOP',
    revenueExposure: '60%',
    revenueMeta: 'Critical Telemetry Pipeline Vendor ($620k Spend)',
    opsExposure: '65%',
    opsMeta: 'Vendor management review cycle requires legal fast-track',
    ackVal: '30% (Under Review)',
    ackBar: '30%',
    ackMeta: 'Procurement notified, awaiting legal brief',
    cx: 740,
    cy: 118,
    reasoning: {
      step1: 'Sec 5.2 Addendum',
      step2: 'Sub-processor',
      step3: 'Vendor SOP 2.0',
      step4Delta: '30d Deficit',
      step4Desc: 'Notice Gap',
      step5Sla: '60 Days Notice',
      step5Desc: 'Prior Notice',
      step6Owner: 'Procurement',
      step6Status: 'Review Pending',
      step7Score: '71',
      step7Tag: 'HIGH RISK',
      step7Level: 'Tier 2 Escalation'
    },
    cascade: {
      stage1: 'Sub-processor contracted without 60d lead time.',
      stage2: 'Notice delivered 30 days late under SLA.',
      stage3: 'Customer issues formal objection to sub-processor.',
      stage4: 'Service deployment delayed 4 weeks.',
      stage5: 'Contract breach penalty & vendor re-negotiation.'
    }
  },
  'Customer B': {
    shortName: 'Customer B',
    name: 'Customer B Enterprise License',
    clause: 'Continuous Audit & Penetration Access Mismatch',
    riskScore: '65 / 100',
    scoreNum: 65,
    tag: 'HIGH RISK',
    tier: 'high',
    impact: '$950k ARR • Healthcare Tech',
    contractSnippet: '“Customer reserves right to perform <span class="bg-error-container text-error not-italic font-bold px-1 rounded">unscheduled annual black-box penetration tests</span> against live production clusters.”',
    policySnippet: '“Production testing requires <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">14 business days pre-clearance</span> with isolated sandboxing to protect multi-tenant integrity.”',
    rawClauseText: '“Customer reserves right to perform unscheduled annual black-box penetration tests against live production clusters.”',
    mismatchDelta: 'Unscheduled Pen-Test Exposure',
    contractOwner: 'Security Operations',
    sla: 'Unscheduled Pen-Test',
    baseline: '14 Days Pre-Clearance',
    deadline: '12 hours',
    finding: 'FIND-1027',
    findingDoc: '• Customer B Enterprise License v4.0',
    section: 'Sec 11.3',
    sectionMeta: 'Section 11.3 • Page 22, Line 150',
    enforceability: 'Enterprise Master Terms',
    penalty: 'Penalty: Uncapped Liability on Downtime',
    penaltyFull: 'Direct Downtime Indemnification & Multi-tenant Liability',
    scoreText: 'Elevated Security Liability',
    urgency: '62%',
    urgencyMeta: 'Customer B notified intent to run security audit Q3',
    deltaRate: '58%',
    deltaMeta: 'Zero pre-notification conflicts with multi-tenant SOC guidelines',
    revenueExposure: '55%',
    revenueMeta: 'Tier 2 Healthcare Strategic Customer ($950k ARR)',
    opsExposure: '60%',
    opsMeta: 'Production clusters lack tenant-isolated penetration cages',
    ackVal: '20% (Assigned)',
    ackBar: '20%',
    ackMeta: 'SecOps lead reviewing waiver addendum',
    cx: 696,
    cy: 139,
    reasoning: {
      step1: 'Sec 11.3 License',
      step2: 'Pen-Test Access',
      step3: 'SecOps SOP 3.4',
      step4Delta: 'No Notice',
      step4Desc: 'Tenant Hazard',
      step5Sla: 'On-Demand',
      step5Desc: 'Live Cluster',
      step6Owner: 'SecOps Desk',
      step6Status: 'Reviewing Draft',
      step7Score: '65',
      step7Tag: 'HIGH RISK',
      step7Level: 'Tier 2 Escalation'
    },
    cascade: {
      stage1: 'Customer initiates unannounced penetration test.',
      stage2: 'Production WAF throttles customer security probe.',
      stage3: 'Customer claims breach of testing covenant.',
      stage4: 'Demands full compensation for aborted assessment.',
      stage5: 'Contract dispute escalated to executive sponsor.'
    }
  },
  'Customer I': {
    shortName: 'Cust I',
    name: 'Customer I Enterprise Addendum',
    clause: 'SIEM Log Streaming & Batch Telemetry Retention',
    riskScore: '64 / 100',
    scoreNum: 64,
    tag: 'HIGH RISK',
    tier: 'high',
    impact: '$820k ARR • FinTech Services',
    contractSnippet: '“Audit logs and security events must be synchronized to Client S3 buckets <span class="bg-error-container text-error not-italic font-bold px-1 rounded">within 6 hours via dedicated batch streaming</span>.”',
    policySnippet: '“Production cluster telemetry queue is processed on a standard <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">12-hour asynchronous delivery batch</span>.”',
    rawClauseText: '“Audit logs and security events must be synchronized to Client S3 buckets within 6 hours via dedicated batch streaming.”',
    mismatchDelta: '6-Hour Batch Latency Gap',
    contractOwner: 'SecOps & Engineering',
    sla: '6 Hours Batch SIEM',
    baseline: '12 Hours Queue',
    deadline: '3 days remaining',
    finding: 'FIND-1028',
    findingDoc: '• Customer I FinTech Addendum v2.0',
    section: 'Sec 4.4',
    sectionMeta: 'Section 4.4 • Page 16, Line 92',
    enforceability: 'FinTech Compliance Schedule',
    penalty: 'Penalty: Service Credit Offset (15%)',
    penaltyFull: '15% Monthly Invoice Credit for Latency Breach',
    scoreText: 'Elevated Latency Exposure',
    urgency: '60%',
    urgencyMeta: 'Telemetry pipeline latency hovering at 9.4 hours average',
    deltaRate: '55%',
    deltaMeta: '6-hour shortfall between queue cycle and contract threshold',
    revenueExposure: '52%',
    revenueMeta: 'Tier 2 FinTech Core Banking Partner ($820k ARR)',
    opsExposure: '58%',
    opsMeta: 'Requires tuning Kafka consumer groups for dedicated pipeline',
    ackVal: '40% (In Progress)',
    ackBar: '40%',
    ackMeta: 'Engineering ticket filed for consumer group scaling',
    cx: 640,
    cy: 142,
    reasoning: {
      step1: 'Sec 4.4 FinTech',
      step2: 'SIEM Stream',
      step3: 'Queue SOP 1.8',
      step4Delta: '6h Latency',
      step4Desc: 'Batch Lag',
      step5Sla: '6h Max Lag',
      step5Desc: 'S3 Sync',
      step6Owner: 'Data Eng',
      step6Status: 'Tuning Pipeline',
      step7Score: '64',
      step7Tag: 'HIGH RISK',
      step7Level: 'Tier 2 Escalation'
    },
    cascade: {
      stage1: 'Customer SIEM flags 8-hour log ingestion gap.',
      stage2: 'Automated compliance ticket opened by customer.',
      stage3: 'Failure to furnish required transaction audit trail.',
      stage4: 'Customer exercises 15% SLA billing credit.',
      stage5: 'Annual contract renewal placed on contingency review.'
    }
  },
  'Customer J': {
    shortName: 'Cust J',
    name: 'Customer J Cloud Services Agreement',
    clause: 'Critical Vulnerability Patch Remediation SLA',
    riskScore: '62 / 100',
    scoreNum: 62,
    tag: 'HIGH RISK',
    tier: 'high',
    impact: '$740k ARR • GovTech',
    contractSnippet: '“CVEs rated CVSS 9.0+ must be patched in all production environments <span class="bg-error-container text-error not-italic font-bold px-1 rounded">within 7 calendar days</span> of publication.”',
    policySnippet: '“Standard engineering patch cycle operates on a <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">14-day bi-weekly sprint deployment</span> cadence.”',
    rawClauseText: '“CVEs rated CVSS 9.0+ must be patched in all production environments within 7 calendar days of publication.”',
    mismatchDelta: '7-Day Zero-Day Remediation Gap',
    contractOwner: 'Infrastructure Security',
    sla: '7 Days Patching',
    baseline: '14 Days Sprint',
    deadline: '4 days remaining',
    finding: 'FIND-1029',
    findingDoc: '• Customer J Cloud Services Agreement',
    section: 'Sec 9.1',
    sectionMeta: 'Section 9.1 • Page 26, Line 188',
    enforceability: 'Public Sector Governance Addendum',
    penalty: 'Penalty: Immediate Audit Escalation',
    penaltyFull: 'Mandatory Government Security Audit & Disqualification',
    scoreText: 'Elevated Patching Risk',
    urgency: '58%',
    urgencyMeta: '2 high CVE advisories active in upstream libraries',
    deltaRate: '50%',
    deltaMeta: 'Bi-weekly release cadence lags 7-day contractual deadline',
    revenueExposure: '48%',
    revenueMeta: 'Tier 2 Government Agency Account ($740k ARR)',
    opsExposure: '52%',
    opsMeta: 'Out-of-band hotfix release process requires QA sign-off',
    ackVal: '35% (Triaged)',
    ackBar: '35%',
    ackMeta: 'SecOps hotfix scheduled for Friday maintenance',
    cx: 600,
    cy: 148,
    reasoning: {
      step1: 'Sec 9.1 CSA',
      step2: 'CVE Patching',
      step3: 'Sprint SOP 4.2',
      step4Delta: '7d Gap',
      step4Desc: 'Sprint Lag',
      step5Sla: '7 Days SLA',
      step5Desc: 'CVSS 9.0+',
      step6Owner: 'Infra Sec',
      step6Status: 'Hotfix Scheduled',
      step7Score: '62',
      step7Tag: 'HIGH RISK',
      step7Level: 'Tier 2 Escalation'
    },
    cascade: {
      stage1: 'Zero-day vulnerability reaches day 8 without hotfix.',
      stage2: 'Breach of GovTech mandatory remediation timeline.',
      stage3: 'Agency compliance officer issues warning notice.',
      stage4: 'Service placed on conditional security probation.',
      stage5: 'Risk of federal agency contract cancellation.'
    }
  },
  'Customer C': {
    shortName: 'Customer C',
    name: 'Customer C Standard Terms',
    clause: 'Data Retention & Purge Cadence Discrepancy',
    riskScore: '48 / 100',
    scoreNum: 48,
    tag: 'MEDIUM RISK',
    tier: 'medium',
    impact: '$320k ARR • Retail',
    contractSnippet: '“All customer logs and backups must be completely sanitized <span class="bg-error-container text-error not-italic font-bold px-1 rounded">within 30 days</span> of service termination.”',
    policySnippet: '“Standard cold storage archives persist for <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">90 days</span> prior to cryptographically certified deletion.”',
    rawClauseText: '“All customer logs must be completely sanitized within 30 days of service termination.”',
    mismatchDelta: '60-Day Purge Delay',
    contractOwner: 'Data Governance',
    sla: '30 Days Purge',
    baseline: '90 Days Retention',
    deadline: '30 days',
    finding: 'FIND-1030',
    findingDoc: '• Customer C Standard Terms v1.4',
    section: 'Sec 6.3',
    sectionMeta: 'Section 6.3 • Page 19, Line 104',
    enforceability: 'Commercial Standard Terms',
    penalty: 'Penalty: Statutory Non-Compliance Notice',
    penaltyFull: 'Certified Deletion Audit with $50k Liquidated Damages',
    scoreText: 'Moderate Governance Exposure',
    urgency: '45%',
    urgencyMeta: 'Account active; purge trigger only applies upon contract offboarding',
    deltaRate: '40%',
    deltaMeta: 'Cold archive expiration offset of 60 days exceeds contract standard',
    revenueExposure: '35%',
    revenueMeta: 'Retail Multi-Store Customer ($320k ARR)',
    opsExposure: '40%',
    opsMeta: 'Requires automated retention policy tag override in S3 bucket',
    ackVal: '50% (Configured)',
    ackBar: '50%',
    ackMeta: 'Custom lifecycle rule configured for Customer C tenant',
    cx: 564,
    cy: 196,
    reasoning: {
      step1: 'Sec 6.3 Terms',
      step2: 'Log Purge',
      step3: 'Archive Policy',
      step4Delta: '60d Offset',
      step4Desc: 'Purge Delay',
      step5Sla: '30 Days Max',
      step5Desc: 'Cold Storage',
      step6Owner: 'Data Gov',
      step6Status: 'Lifecycle Rule Active',
      step7Score: '48',
      step7Tag: 'MEDIUM RISK',
      step7Level: 'Governance Review'
    },
    cascade: {
      stage1: 'Service terminates without custom purge tag.',
      stage2: 'Logs persist in Glacier storage until day 90.',
      stage3: 'Customer requests formal destruction certificate at day 45.',
      stage4: 'Unable to certify early deletion without manual script.',
      stage5: 'Minor billing dispute and administrative friction.'
    }
  },
  'Customer F': {
    shortName: 'Customer F',
    name: 'Customer F Master Agreement',
    clause: 'Annual SOC 2 Type II Attestation Delivery Window',
    riskScore: '45 / 100',
    scoreNum: 45,
    tag: 'MEDIUM RISK',
    tier: 'medium',
    impact: '$290k ARR • Logistics',
    contractSnippet: '“Annual SOC 2 Type II report must be delivered to customer <span class="bg-error-container text-error not-italic font-bold px-1 rounded">within 45 days</span> of audit completion.”',
    policySnippet: '“Corporate compliance publishes finalized SOC 2 attestation pack on a <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">60-day review cycle</span>.”',
    rawClauseText: '“Annual SOC 2 Type II report must be delivered to customer within 45 days of audit completion.”',
    mismatchDelta: '15-Day Attestation Delivery Discrepancy',
    contractOwner: 'Compliance & Audit',
    sla: '45 Days SOC 2 Attestation',
    baseline: '60 Days Cycle',
    deadline: '22 days remaining',
    finding: 'FIND-1031',
    findingDoc: '• Customer F Master Agreement',
    section: 'Sec 7.2',
    sectionMeta: 'Section 7.2 • Page 15, Line 80',
    enforceability: 'Annual Audit Obligation',
    penalty: 'Penalty: Customer Review Hold',
    penaltyFull: 'Security Clearance Hold on Next Renewal',
    scoreText: 'Moderate Compliance Friction',
    urgency: '42%',
    urgencyMeta: 'SOC 2 Type II report currently undergoing external CPA sign-off',
    deltaRate: '38%',
    deltaMeta: '15-day acceleration needed to meet customer contractual deadline',
    revenueExposure: '30%',
    revenueMeta: 'Logistics Enterprise Account ($290k ARR)',
    opsExposure: '35%',
    opsMeta: 'Audit pack dissemination can be expedited via trust center',
    ackVal: '60% (Scheduled)',
    ackBar: '60%',
    ackMeta: 'Trust portal automated delivery enabled for Customer F',
    cx: 450,
    cy: 207,
    reasoning: {
      step1: 'Sec 7.2 Master',
      step2: 'SOC 2 Pack',
      step3: 'Audit Review',
      step4Delta: '15d Lead',
      step4Desc: 'Review Cycle',
      step5Sla: '45 Days SLA',
      step5Desc: 'CPA Pack',
      step6Owner: 'Compliance',
      step6Status: 'Sign-off Pending',
      step7Score: '45',
      step7Tag: 'MEDIUM RISK',
      step7Level: 'Governance Review'
    },
    cascade: {
      stage1: 'SOC 2 audit completed by external firm.',
      stage2: 'Report publication takes full 60 days internally.',
      stage3: 'Customer F logs contractual late notice at day 46.',
      stage4: 'Procurement holds upcoming expansion order.',
      stage5: 'Resolved with expedited delivery and apology memo.'
    }
  },
  'Customer D': {
    shortName: 'Customer D',
    name: 'Customer D Corporate Agreement',
    clause: 'Standard SLA & Platform Uptime Guarantee',
    riskScore: '22 / 100',
    scoreNum: 22,
    tag: 'LOW RISK',
    tier: 'low',
    impact: '$210k ARR • Mid-market',
    contractSnippet: '“Target platform availability of <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">99.9%</span> excluding scheduled weekly maintenance windows.”',
    policySnippet: '“Platform infrastructure engineering maintains target uptime SLA of <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">99.95%</span> on primary clusters.”',
    rawClauseText: '“Target platform availability of 99.9% excluding scheduled weekly maintenance windows.”',
    mismatchDelta: 'Compliant (Internal SLA Exceeds Contract)',
    contractOwner: 'Site Reliability Engineering',
    sla: '99.9% Uptime',
    baseline: '99.95% Target',
    deadline: 'Reconciled',
    finding: 'FIND-1032',
    findingDoc: '• Customer D Corporate Agreement',
    section: 'Sec 5.1',
    sectionMeta: 'Section 5.1 • Page 8, Line 50',
    enforceability: 'Standard Availability SLA',
    penalty: 'Penalty: Tiered Service Credit',
    penaltyFull: 'Standard Tiered 5% Service Credit on Outage',
    scoreText: 'Low Risk / Stable Alignment',
    urgency: '15%',
    urgencyMeta: 'Historical uptime at 99.98% over past 12 trailing months',
    deltaRate: '10%',
    deltaMeta: 'Internal policy provides positive buffer exceeding commitment',
    revenueExposure: '20%',
    revenueMeta: 'Mid-Market SaaS Client ($210k ARR)',
    opsExposure: '15%',
    opsMeta: 'Standard automated datadog health probes tracking SLA',
    ackVal: '95% (Healthy)',
    ackBar: '95%',
    ackMeta: 'SLO dashboards green, zero active alerts',
    cx: 388,
    cy: 284,
    reasoning: {
      step1: 'Sec 5.1 SLA',
      step2: 'Availability',
      step3: 'SRE Playbook',
      step4Delta: '+0.05% Lead',
      step4Desc: 'Buffer Safe',
      step5Sla: '99.9% Target',
      step5Desc: 'Exceeded',
      step6Owner: 'SRE Team',
      step6Status: 'SLO Green',
      step7Score: '22',
      step7Tag: 'LOW RISK',
      step7Level: 'Stable Portfolio'
    },
    cascade: {
      stage1: 'Minor scheduled maintenance completed as planned.',
      stage2: 'Uptime recorded at 99.97% for the current billing cycle.',
      stage3: 'Customer SLA report automatically delivered via API.',
      stage4: 'Zero SLA service credits requested or incurred.',
      stage5: 'Account flagged for routine frictionless renewal.'
    }
  },
  'Customer G': {
    shortName: 'Cust G',
    name: 'Customer G Standard License',
    clause: 'Billing Discrepancy & Dispute Resolution Window',
    riskScore: '15 / 100',
    scoreNum: 15,
    tag: 'LOW RISK',
    tier: 'low',
    impact: '$150k ARR • Media',
    contractSnippet: '“Invoice disputes must be logged in writing <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">within 30 days</span> of invoice generation.”',
    policySnippet: '“Finance operations runs <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">monthly auto-reconciliation</span> with automated 45-day dispute grace periods.”',
    rawClauseText: '“Invoice disputes must be logged in writing within 30 days of invoice generation.”',
    mismatchDelta: 'Compliant (Generous Customer Grace Window)',
    contractOwner: 'Billing Operations',
    sla: '30 Days Claim Window',
    baseline: 'Monthly Auto-Reconciliation',
    deadline: 'Compliant',
    finding: 'FIND-1033',
    findingDoc: '• Customer G Standard License v1.2',
    section: 'Sec 3.4',
    sectionMeta: 'Section 3.4 • Page 6, Line 35',
    enforceability: 'Standard Billing Terms',
    penalty: 'Penalty: Dispute Waiver',
    penaltyFull: 'Uncontested Balance Settlement',
    scoreText: 'Low Risk / Compliant',
    urgency: '12%',
    urgencyMeta: 'Zero open billing disputes in trailing 4 billing quarters',
    deltaRate: '8%',
    deltaMeta: '15-day internal policy grace protects against friction',
    revenueExposure: '15%',
    revenueMeta: 'Digital Media Customer ($150k ARR)',
    opsExposure: '10%',
    opsMeta: 'Automated Stripe billing reconciliation operational',
    ackVal: '98% (Compliant)',
    ackBar: '98%',
    ackMeta: 'All invoices reconciled and up to date',
    cx: 280,
    cy: 310,
    reasoning: {
      step1: 'Sec 3.4 Terms',
      step2: 'Billing Window',
      step3: 'Finance SOP',
      step4Delta: '+15d Grace',
      step4Desc: 'Generous Window',
      step5Sla: '30 Days SLA',
      step5Desc: 'Reconciled',
      step6Owner: 'Billing Ops',
      step6Status: 'All Clear',
      step7Score: '15',
      step7Tag: 'LOW RISK',
      step7Level: 'Stable Portfolio'
    },
    cascade: {
      stage1: 'Monthly invoice issued via automated billing engine.',
      stage2: 'Reconciliation verified against usage meter.',
      stage3: 'No discrepancies detected in customer log audit.',
      stage4: 'Payment processed smoothly on standard Net-30.',
      stage5: 'Account in pristine contractual compliance standing.'
    }
  },
  'Customer H': {
    shortName: 'Cust H',
    name: 'Customer H Pilot Agreement',
    clause: 'Technical Support First-Response SLA Buffer',
    riskScore: '11 / 100',
    scoreNum: 11,
    tag: 'LOW RISK',
    tier: 'low',
    impact: '$95k ARR • Startup Pilot',
    contractSnippet: '“Priority 1 critical tickets must receive initial engineering response <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">within 8 hours</span>.”',
    policySnippet: '“Global Customer Support engineering responds to all P1 incidents <span class="bg-secondary-container text-primary not-italic font-bold px-1 rounded">within 2 hours</span> median response time.”',
    rawClauseText: '“Priority 1 critical tickets must receive initial engineering response within 8 hours.”',
    mismatchDelta: 'Compliant (6-Hour Operational Buffer)',
    contractOwner: 'Customer Support',
    sla: '8 Hours Support Response',
    baseline: '2 Hours Median Response',
    deadline: 'Compliant',
    finding: 'FIND-1034',
    findingDoc: '• Customer H Pilot Agreement',
    section: 'Sec 2.5',
    sectionMeta: 'Section 2.5 • Page 5, Line 22',
    enforceability: 'Pilot Evaluation Terms',
    penalty: 'Penalty: Pilot Milestone Credit',
    penaltyFull: 'Extended Pilot Evaluation Period',
    scoreText: 'Minimal Risk / Optimal Buffer',
    urgency: '8%',
    urgencyMeta: 'Zendesk queue median turnaround currently 1.2 hours',
    deltaRate: '5%',
    deltaMeta: 'Support desk comfortably outperforms 8-hour target',
    revenueExposure: '10%',
    revenueMeta: 'Emerging Startup Pilot ($95k ARR)',
    opsExposure: '8%',
    opsMeta: '24/7 follow-the-sun support rotation covers all pilot accounts',
    ackVal: '99% (Optimal)',
    ackBar: '99%',
    ackMeta: 'P1 queue empty, zero pending pilot tickets',
    cx: 180,
    cy: 325,
    reasoning: {
      step1: 'Sec 2.5 Pilot',
      step2: 'Support SLA',
      step3: 'Support SOP',
      step4Delta: '+6h Surplus',
      step4Desc: 'Safe Buffer',
      step5Sla: '8h SLA Target',
      step5Desc: 'Surpassed',
      step6Owner: 'Customer Support',
      step6Status: 'Fast Response',
      step7Score: '11',
      step7Tag: 'LOW RISK',
      step7Level: 'Stable Portfolio'
    },
    cascade: {
      stage1: 'Pilot customer submits technical inquiry.',
      stage2: 'Support engineer acknowledges within 45 minutes.',
      stage3: 'Root cause identified and resolved in 2.1 hours.',
      stage4: 'Customer satisfaction score logged at 5/5 stars.',
      stage5: 'High conversion probability to full enterprise license.'
    }
  }
};

// Aliases for abbreviated node identifiers
contractData['Cust I'] = contractData['Customer I'];
contractData['Cust J'] = contractData['Customer J'];
contractData['Cust G'] = contractData['Customer G'];
contractData['Cust H'] = contractData['Customer H'];

// Global state for active contract selection and tier filter
let currentlySelectedContractKey = 'Customer A';
let currentTierFilter = 'all';

// Toast Trigger Helper
function showToast(title, desc, icon = 'check_circle') {
  const toast = document.getElementById('actionToast');
  const tTitle = document.getElementById('toastTitle');
  const tDesc = document.getElementById('toastDesc');
  const tIcon = document.getElementById('toastIcon');

  if (toast && tTitle && tDesc && tIcon) {
    tTitle.innerText = title;
    tDesc.innerText = desc;
    tIcon.innerText = icon;

    toast.classList.remove('opacity-0', 'pointer-events-none');
    toast.classList.add('opacity-100');

    if (toast._timer) clearTimeout(toast._timer);
    toast._timer = setTimeout(() => {
      toast.classList.remove('opacity-100');
      toast.classList.add('opacity-0', 'pointer-events-none');
    }, 3500);
  }
}

// Update HUD Preview temporarily on mouse hover
function updateScatterHudPreview(key) {
  const item = contractData[key];
  if (!item) return;
  const hStatus = document.getElementById('hudStatus');
  const hName = document.getElementById('hudName');
  const hMeta = document.getElementById('hudMeta');
  const hScore = document.getElementById('hudScore');
  const hSla = document.getElementById('hudSla');
  const hBaseline = document.getElementById('hudBaseline');
  const hOwner = document.getElementById('hudOwner');

  if (hStatus) hStatus.innerText = 'Previewing Node';
  if (hName) hName.innerText = item.name;
  if (hMeta) hMeta.innerText = item.impact;
  if (hScore) hScore.innerText = item.riskScore;
  if (hSla) hSla.innerText = item.sla;
  if (hBaseline) hBaseline.innerText = item.baseline;
  if (hOwner) hOwner.innerText = item.contractOwner;
}

// Restore HUD to currently active focused target
function restoreScatterHud() {
  const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
  if (!item) return;
  const hStatus = document.getElementById('hudStatus');
  const hName = document.getElementById('hudName');
  const hMeta = document.getElementById('hudMeta');
  const hScore = document.getElementById('hudScore');
  const hSla = document.getElementById('hudSla');
  const hBaseline = document.getElementById('hudBaseline');
  const hOwner = document.getElementById('hudOwner');

  if (hStatus) hStatus.innerText = 'Focused Target';
  if (hName) hName.innerText = item.name;
  if (hMeta) hMeta.innerText = item.impact;
  if (hScore) hScore.innerText = item.riskScore;
  if (hSla) hSla.innerText = item.sla;
  if (hBaseline) hBaseline.innerText = item.baseline;
  if (hOwner) hOwner.innerText = item.contractOwner;
}

// Primary Contract Selection Function
function selectContract(key, showFeedbackToast = true) {
  const item = contractData[key];
  if (!item) return;

  currentlySelectedContractKey = key;

  // 1. Reposition Dynamic Active Halo Circle in SVG
  const halo = document.getElementById('selectedHaloCircle');
  if (halo && item.cx !== undefined && item.cy !== undefined) {
    halo.setAttribute('cx', item.cx);
    halo.setAttribute('cy', item.cy);
  }

  // 2. Update Floating Tooltip HUD Card
  const hStatus = document.getElementById('hudStatus');
  const hPing = document.getElementById('hudPing');
  const hScore = document.getElementById('hudScore');
  const hName = document.getElementById('hudName');
  const hMeta = document.getElementById('hudMeta');
  const hSla = document.getElementById('hudSla');
  const hBaseline = document.getElementById('hudBaseline');
  const hOwner = document.getElementById('hudOwner');

  if (hStatus) hStatus.innerText = 'Focused Target';
  if (hName) hName.innerText = item.name;
  if (hMeta) hMeta.innerText = item.impact;
  if (hScore) hScore.innerText = item.riskScore;
  if (hSla) hSla.innerText = item.sla;
  if (hBaseline) hBaseline.innerText = item.baseline;
  if (hOwner) hOwner.innerText = item.contractOwner;

  // Dynamic color tint on HUD badge according to tier
  if (hScore && hStatus && hPing) {
    if (item.tier === 'critical') {
      hScore.className = 'font-code-md text-code-md bg-error-container text-error px-2 py-0.5 rounded font-bold';
      hStatus.className = 'font-code-sm text-code-sm uppercase font-bold text-error';
      hPing.className = 'w-2.5 h-2.5 rounded-full bg-error animate-ping';
    } else if (item.tier === 'high') {
      hScore.className = 'font-code-md text-code-md bg-amber-100 text-amber-800 px-2 py-0.5 rounded font-bold';
      hStatus.className = 'font-code-sm text-code-sm uppercase font-bold text-amber-700';
      hPing.className = 'w-2.5 h-2.5 rounded-full bg-amber-500 animate-ping';
    } else if (item.tier === 'medium') {
      hScore.className = 'font-code-md text-code-md bg-secondary-container text-primary px-2 py-0.5 rounded font-bold';
      hStatus.className = 'font-code-sm text-code-sm uppercase font-bold text-secondary';
      hPing.className = 'w-2.5 h-2.5 rounded-full bg-secondary animate-ping';
    } else {
      hScore.className = 'font-code-md text-code-md bg-primary-container text-primary px-2 py-0.5 rounded font-bold';
      hStatus.className = 'font-code-sm text-code-sm uppercase font-bold text-primary';
      hPing.className = 'w-2.5 h-2.5 rounded-full bg-primary animate-ping';
    }
  }

  // 3. Update Root-Cause Detail Panel Header
  const dTag = document.getElementById('detailTag');
  const dFinding = document.getElementById('detailFinding');
  const dDocMeta = document.getElementById('detailDocMeta');
  const dTitle = document.getElementById('detailTitle');
  const dScoreText = document.getElementById('detailScoreText');
  const dScoreGauge = document.getElementById('detailScoreGauge');

  if (dTag) {
    dTag.innerText = item.tag;
    if (item.tier === 'critical') dTag.className = 'font-code-sm text-code-sm bg-error text-on-error px-2.5 py-0.5 rounded font-semibold uppercase tracking-wide';
    else if (item.tier === 'high') dTag.className = 'font-code-sm text-code-sm bg-amber-600 text-white px-2.5 py-0.5 rounded font-semibold uppercase tracking-wide';
    else if (item.tier === 'medium') dTag.className = 'font-code-sm text-code-sm bg-secondary text-on-secondary px-2.5 py-0.5 rounded font-semibold uppercase tracking-wide';
    else dTag.className = 'font-code-sm text-code-sm bg-primary text-on-primary px-2.5 py-0.5 rounded font-semibold uppercase tracking-wide';
  }

  if (dFinding) dFinding.innerText = item.finding;
  if (dDocMeta) dDocMeta.innerText = item.findingDoc;
  if (dTitle) dTitle.innerText = item.clause;

  if (dScoreText) {
    dScoreText.innerText = item.scoreText;
    if (item.tier === 'critical') dScoreText.className = 'font-title-sm text-title-sm text-error font-bold';
    else if (item.tier === 'high') dScoreText.className = 'font-title-sm text-title-sm text-amber-700 font-bold';
    else if (item.tier === 'medium') dScoreText.className = 'font-title-sm text-title-sm text-secondary font-bold';
    else dScoreText.className = 'font-title-sm text-title-sm text-primary font-bold';
  }

  if (dScoreGauge) {
    dScoreGauge.innerText = item.riskScore;
    if (item.tier === 'critical') dScoreGauge.className = 'font-code-md text-headline-sm font-bold bg-error-container text-error px-3.5 py-1 rounded-lg';
    else if (item.tier === 'high') dScoreGauge.className = 'font-code-md text-headline-sm font-bold bg-amber-100 text-amber-800 px-3.5 py-1 rounded-lg';
    else if (item.tier === 'medium') dScoreGauge.className = 'font-code-md text-headline-sm font-bold bg-secondary-container text-primary px-3.5 py-1 rounded-lg';
    else dScoreGauge.className = 'font-code-md text-headline-sm font-bold bg-primary-container text-primary px-3.5 py-1 rounded-lg';
  }

  // 4. Update Mismatch Comparison Side-by-Side
  const dMismatchPill = document.getElementById('detailMismatchPill');
  const dClauseLabel = document.getElementById('detailClauseLabel');
  const dContractSnippet = document.getElementById('detailContractSnippet');
  const dContractPenalty = document.getElementById('detailContractPenalty');
  const dPolicySnippet = document.getElementById('detailPolicySnippet');

  if (dMismatchPill) dMismatchPill.innerText = item.mismatchDelta;
  if (dClauseLabel) dClauseLabel.innerHTML = `<span class="material-symbols-outlined text-[16px]">description</span> Contract Clause (${item.shortName || key})`;
  if (dContractSnippet) dContractSnippet.innerHTML = item.contractSnippet;
  if (dContractPenalty) dContractPenalty.innerText = item.penalty;
  if (dPolicySnippet) dPolicySnippet.innerHTML = item.policySnippet;

  // 5. Update Attribution Factor Progress Bars
  const fUrgVal = document.getElementById('factorUrgencyVal');
  const fUrgBar = document.getElementById('factorUrgencyBar');
  const fUrgMeta = document.getElementById('factorUrgencyMeta');
  const fDeltaVal = document.getElementById('factorDeltaVal');
  const fDeltaBar = document.getElementById('factorDeltaBar');
  const fDeltaMeta = document.getElementById('factorDeltaMeta');
  const fRevVal = document.getElementById('factorRevenueVal');
  const fRevBar = document.getElementById('factorRevenueBar');
  const fRevMeta = document.getElementById('factorRevenueMeta');
  const fOpsVal = document.getElementById('factorOpsVal');
  const fOpsBar = document.getElementById('factorOpsBar');
  const fOpsMeta = document.getElementById('factorOpsMeta');
  const fAckVal = document.getElementById('factorAckVal');
  const fAckBar = document.getElementById('factorAckBar');
  const fAckMeta = document.getElementById('factorAckMeta');

  if (fUrgVal) fUrgVal.innerText = item.urgency;
  if (fUrgBar) fUrgBar.style.width = item.urgency;
  if (fUrgMeta) fUrgMeta.innerText = item.urgencyMeta;

  if (fDeltaVal) fDeltaVal.innerText = item.deltaRate;
  if (fDeltaBar) fDeltaBar.style.width = item.deltaRate;
  if (fDeltaMeta) fDeltaMeta.innerText = item.deltaMeta;

  if (fRevVal) fRevVal.innerText = item.revenueExposure;
  if (fRevBar) fRevBar.style.width = item.revenueExposure;
  if (fRevMeta) fRevMeta.innerText = item.revenueMeta;

  if (fOpsVal) fOpsVal.innerText = item.opsExposure;
  if (fOpsBar) fOpsBar.style.width = item.opsExposure;
  if (fOpsMeta) fOpsMeta.innerText = item.opsMeta;

  if (fAckVal) fAckVal.innerText = item.ackVal;
  if (fAckBar) fAckBar.style.width = item.ackBar;
  if (fAckMeta) fAckMeta.innerText = item.ackMeta;

  // 6. Update Visual Reasoning Chain Nodes
  const rStep1 = document.getElementById('reasonStep1Clause');
  const rStep2 = document.getElementById('reasonStep2Obl');
  const rStep3 = document.getElementById('reasonStep3Policy');
  const rStep4Delta = document.getElementById('reasonStep4Delta');
  const rStep4Desc = document.getElementById('reasonStep4Desc');
  const rStep5Sla = document.getElementById('reasonStep5Sla');
  const rStep5Desc = document.getElementById('reasonStep5Desc');
  const rStep6Owner = document.getElementById('reasonStep6Owner');
  const rStep6Status = document.getElementById('reasonStep6Status');
  const rStep7Score = document.getElementById('reasonStep7Score');
  const rStep7Tag = document.getElementById('reasonStep7Tag');
  const rStep7Level = document.getElementById('reasonStep7Level');

  if (rStep1) rStep1.innerText = item.reasoning.step1;
  if (rStep2) rStep2.innerText = item.reasoning.step2;
  if (rStep3) rStep3.innerText = item.reasoning.step3;
  if (rStep4Delta) rStep4Delta.innerText = item.reasoning.step4Delta;
  if (rStep4Desc) rStep4Desc.innerText = item.reasoning.step4Desc;
  if (rStep5Sla) rStep5Sla.innerText = item.reasoning.step5Sla;
  if (rStep5Desc) rStep5Desc.innerText = item.reasoning.step5Desc;
  if (rStep6Owner) rStep6Owner.innerText = item.reasoning.step6Owner;
  if (rStep6Status) rStep6Status.innerText = item.reasoning.step6Status;
  if (rStep7Score) rStep7Score.innerText = item.reasoning.step7Score;
  if (rStep7Tag) rStep7Tag.innerText = item.reasoning.step7Tag;
  if (rStep7Level) rStep7Level.innerText = item.reasoning.step7Level;

  // 7. Update Downstream Liability Cascade Stages
  const cStage1 = document.getElementById('cascadeStage1');
  const cStage2 = document.getElementById('cascadeStage2');
  const cStage3 = document.getElementById('cascadeStage3');
  const cStage4 = document.getElementById('cascadeStage4');
  const cStage5 = document.getElementById('cascadeStage5');

  if (cStage1) cStage1.innerText = item.cascade.stage1;
  if (cStage2) cStage2.innerText = item.cascade.stage2;
  if (cStage3) cStage3.innerText = item.cascade.stage3;
  if (cStage4) cStage4.innerText = item.cascade.stage4;
  if (cStage5) cStage5.innerText = item.cascade.stage5;

  // 8. Update Action Buttons text
  const notifyBtnText = document.getElementById('notifyBtnText');
  const viewClauseText = document.getElementById('viewClauseText');
  if (notifyBtnText) notifyBtnText.innerText = `Notify ${item.contractOwner}`;
  if (viewClauseText) viewClauseText.innerText = `View Source Clause (${item.section})`;

  // 9. Subtle visual focus pulse on detail container
  const detailContainer = document.getElementById('riskDetailContainer');
  if (detailContainer) {
    detailContainer.classList.add('ring-2', 'ring-primary/40');
    setTimeout(() => detailContainer.classList.remove('ring-2', 'ring-primary/40'), 400);
  }

  if (showFeedbackToast) {
    showToast('Switched Analysis Target', `Anchored deep inspection to ${item.name}`, 'sync');
  }
}

// Expose selectContract globally on window for inline SVG onclick triggers
window.selectContract = selectContract;
window.contractData = contractData;

// 10. Wire SVG Nodes Hover Preview and Click
document.querySelectorAll('#section-risk-intelligence .scatter-node').forEach(node => {
  const contractKey = node.getAttribute('data-contract');
  node.addEventListener('mouseenter', () => {
    updateScatterHudPreview(contractKey);
  });
  node.addEventListener('mouseleave', () => {
    restoreScatterHud();
  });
});

// 11. Wire Segmented Tier Filters
const tierFilterButtons = document.querySelectorAll('#tierFilters .filter-btn');
tierFilterButtons.forEach(btn => {
  btn.addEventListener('click', () => {
    const filter = btn.getAttribute('data-filter') || 'all';
    currentTierFilter = filter;

    tierFilterButtons.forEach(b => {
      b.classList.remove('bg-primary', 'text-on-primary', 'shadow-xs', 'font-medium');
      b.classList.add('text-on-surface-variant', 'hover:text-on-surface');
    });
    btn.classList.add('bg-primary', 'text-on-primary', 'shadow-xs', 'font-medium');
    btn.classList.remove('text-on-surface-variant', 'hover:text-on-surface');

    let visibleCount = 0;
    let firstMatchingKey = null;

    document.querySelectorAll('#section-risk-intelligence .scatter-node').forEach(node => {
      const nodeTier = node.getAttribute('data-tier');
      const nodeKey = node.getAttribute('data-contract');
      if (filter === 'all' || nodeTier === filter) {
        node.style.opacity = '1';
        node.style.pointerEvents = 'auto';
        visibleCount++;
        if (!firstMatchingKey) firstMatchingKey = nodeKey;
      } else {
        node.style.opacity = '0.12';
        node.style.pointerEvents = 'none';
      }
    });

    if (firstMatchingKey) {
      selectContract(firstMatchingKey, false);
    }

    const filterName = filter.charAt(0).toUpperCase() + filter.slice(1);
    showToast(`Tier Filter: ${filterName}`, `Showing ${visibleCount} contract agreements in view.`, 'filter_alt');
  });
});

// 12. Wire Scatter Plot Real-time Search Input
const scatterSearchInput = document.getElementById('scatterSearch');
if (scatterSearchInput) {
  scatterSearchInput.addEventListener('input', (e) => {
    const query = e.target.value.trim().toLowerCase();

    if (!query) {
      // Restore active tier filter
      document.querySelectorAll('#section-risk-intelligence .scatter-node').forEach(node => {
        const nodeTier = node.getAttribute('data-tier');
        if (currentTierFilter === 'all' || nodeTier === currentTierFilter) {
          node.style.opacity = '1';
          node.style.pointerEvents = 'auto';
        } else {
          node.style.opacity = '0.12';
          node.style.pointerEvents = 'none';
        }
      });
      return;
    }

    let matchCount = 0;
    let firstMatchKey = null;

    document.querySelectorAll('#section-risk-intelligence .scatter-node').forEach(node => {
      const key = node.getAttribute('data-contract');
      const item = contractData[key];
      const searchTarget = (key + ' ' + (item?.name || '') + ' ' + (item?.clause || '') + ' ' + (item?.contractOwner || '') + ' ' + (item?.finding || '') + ' ' + (item?.tag || '')).toLowerCase();

      if (searchTarget.includes(query)) {
        node.style.opacity = '1';
        node.style.pointerEvents = 'auto';
        matchCount++;
        if (!firstMatchKey) firstMatchKey = key;
      } else {
        node.style.opacity = '0.12';
        node.style.pointerEvents = 'none';
      }
    });

    if (firstMatchKey) {
      selectContract(firstMatchKey, false);
    }
  });
}

// 13. Hook Root-Cause Action Buttons with Contextual Data
document.getElementById('notifyBtn')?.addEventListener('click', () => {
  const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
  showToast(`Dispatched ${item.contractOwner} Notification`, `High-priority PagerDuty & Slack alert dispatched for ${item.name}.`, 'emergency_home');
});

document.getElementById('escalateBtn')?.addEventListener('click', () => {
  const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
  showToast('Escalated to VP Compliance', `Direct priority brief sent for ${item.name} (${item.finding}) with draft amendment request.`, 'crisis_alert');
});

// Source Clause Modal Controls
const sourceClauseModal = document.getElementById('source-clause-modal');
const closeClauseModalBtn = document.getElementById('close-clause-modal-btn');
const clauseModalDismiss = document.getElementById('clauseModalDismiss');
const clauseModalCopy = document.getElementById('clauseModalCopy');

function openClauseModal() {
  const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
  const mTitle = document.getElementById('clauseModalTitle');
  const mMeta = document.getElementById('clauseModalMeta');
  const mBody = document.getElementById('clauseModalBody');
  const mPenalty = document.getElementById('clauseModalPenalty');
  const mOwner = document.getElementById('clauseModalOwner');

  if (mTitle) mTitle.innerText = item.name;
  if (mMeta) mMeta.innerText = `${item.sectionMeta} • Enforceability: ${item.enforceability}`;
  if (mBody) mBody.innerText = item.rawClauseText;
  if (mPenalty) mPenalty.innerText = item.penaltyFull;
  if (mOwner) mOwner.innerText = item.contractOwner;

  if (sourceClauseModal) {
    sourceClauseModal.classList.remove('hidden');
    sourceClauseModal.classList.add('flex');
  }
  showToast('Source Document Loaded', `Retrieved ${item.name} (${item.sectionMeta}).`, 'menu_book');
}

function closeClauseModal() {
  if (sourceClauseModal) {
    sourceClauseModal.classList.add('hidden');
    sourceClauseModal.classList.remove('flex');
  }
}

document.getElementById('viewClauseBtn')?.addEventListener('click', openClauseModal);
if (closeClauseModalBtn) closeClauseModalBtn.addEventListener('click', closeClauseModal);
if (clauseModalDismiss) clauseModalDismiss.addEventListener('click', closeClauseModal);
if (sourceClauseModal) {
  sourceClauseModal.addEventListener('click', (e) => {
    if (e.target === sourceClauseModal) closeClauseModal();
  });
}
if (clauseModalCopy) {
  clauseModalCopy.addEventListener('click', () => {
    const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
    if (navigator.clipboard) {
      navigator.clipboard.writeText(item.rawClauseText).then(() => {
        showToast('Clause Copied to Clipboard', `Copied contractual language from ${item.name} (${item.section}).`, 'content_copy');
      });
    } else {
      showToast('Clause Copied', `Copied contractual language from ${item.name}.`, 'content_copy');
    }
  });
}

document.getElementById('simBtn')?.addEventListener('click', () => {
  const item = contractData[currentlySelectedContractKey] || contractData['Customer A'];
  const actionCenterNav = document.querySelector('aside nav a[data-path="action-center"]');
  if (actionCenterNav) {
    showToast('Running Impact Simulator', `Evaluating 12 dependent sub-agreements and SLA clauses for ${item.name}...`, 'network_check');
    setTimeout(() => {
      actionCenterNav.click();
    }, 600);
  } else {
    showToast('Running Impact Simulator', `Evaluating 12 dependent sub-agreements and SLA clauses for ${item.name}...`, 'network_check');
  }
});

// --- RISK INTELLIGENCE: EXPORT RISK DOSSIER MODAL & DOWNLOADS ---
const riskDossierModal = document.getElementById('export-risk-dossier-modal');
const openRiskDossierBtn = document.getElementById('exportReportBtn');
const closeRiskDossierBtn = document.getElementById('close-risk-dossier-modal-btn');
const cancelRiskDossierBtn = document.getElementById('cancel-risk-dossier-modal-btn');

function openRiskDossierModal() {
  if (riskDossierModal) {
    riskDossierModal.classList.remove('hidden');
    riskDossierModal.classList.add('flex');
  }
}

function closeRiskDossierModal() {
  if (riskDossierModal) {
    riskDossierModal.classList.add('hidden');
    riskDossierModal.classList.remove('flex');
  }
}

if (openRiskDossierBtn) openRiskDossierBtn.addEventListener('click', openRiskDossierModal);
if (closeRiskDossierBtn) closeRiskDossierBtn.addEventListener('click', closeRiskDossierModal);
if (cancelRiskDossierBtn) cancelRiskDossierBtn.addEventListener('click', closeRiskDossierModal);
if (riskDossierModal) {
  riskDossierModal.addEventListener('click', (e) => {
    if (e.target === riskDossierModal) closeRiskDossierModal();
  });
}

// Helper to save generated reports to the real backend if connected
async function saveReportToTraceBackend(title, format) {
  if (typeof window.traceApiRequest === 'function') {
    try {
      await window.traceApiRequest('/firebase/reports', {
        method: 'POST',
        body: JSON.stringify({
          report_id: 'report_' + Date.now(),
          title: title + ' (' + format + ')',
          description: 'Generated portfolio risk dossier.',
          status: 'GENERATED',
          risk_score: 88,
          conflict_confidence: 0.94,
          priority: 'CRITICAL',
          findings: []
        })
      });
      if (typeof showTraceToast === 'function') {
        showTraceToast('Report Generated', 'Report saved to workspace and synchronized with Firebase.', 'cloud_done');
      }
    } catch (e) {
      console.error('Failed to sync report to backend:', e);
    }
  }
}

// Format 1: Executive Brief (Markdown)
document.getElementById('export-dossier-md-btn')?.addEventListener('click', () => {
  saveReportToTraceBackend('Executive Risk Brief', 'Markdown');
  const md = `# TRACE Enterprise Governance: Executive Risk Intelligence Dossier
**Generated:** ${new Date().toUTCString()}
**Classification:** CONFIDENTIAL // CISO & GENERAL COUNSEL BRIEFING
**Engine:** Automated Governance Matrix v4.8
**Portfolio Coverage:** 52 Active Enterprise Master Agreements & Sub-processors

---

## 1. Executive Summary & C-Level Mandate
The TRACE Governance Engine has identified **2 Critical Attention** obligations and **4 Elevated Exposure** contractual clauses requiring immediate mitigation. Current unmitigated portfolio ARR exposure totals **$6.29M**, driven primarily by real-time incident disclosure SLA tensions and EU data sovereignty geo-fencing restrictions.

---

## 2. Critical Attention Contracts (SLA Breach & Default Vulnerability)

### Customer A — Enterprise Agreement (Score: 88/100)
- **Primary Clause:** Section 3.2 Security Incident Reporting
- **Contract Mandate:** Formal client notification within 4 hours of breach discovery.
- **Internal Policy Default:** SecOps SOP 5.1 specifies 24-hour response runway.
- **Identified Delta:** Potential 20-Hour Obligation Gap ($2.4M ARR exposure).
- **Remediation Owner:** Security Operations & VP Legal.
- **Action Required:** Immediate grace-period waiver or SecOps SLA escalation protocol.

### Customer E — Master SaaS Contract (Score: 82/100)
- **Primary Clause:** EU Data Sovereignty & Frankfurt Storage Jurisdiction
- **Contract Mandate:** PII metadata exclusively restricted to Frankfurt AWS clusters without cross-border replication.
- **Internal Policy Default:** Automated disaster recovery asynchronously mirrors snapshots to Virginia/Ireland regions.
- **Identified Delta:** Direct EU GDPR Chapter V cross-border transfer violation ($1.8M ARR exposure).
- **Remediation Owner:** Infrastructure & SecOps.
- **Action Required:** Deploy geo-isolated Frankfurt disaster recovery cluster.

---

## 3. High & Elevated Risk Portfolio Registry

| Counterparty | Risk Score | Clause / Vulnerability | Financial Exposure | Identified Delta | SLA Window | Owner |
|---|---|---|---|---|---|---|
| Customer A | 88 / 100 | Incident Reporting SLA Mismatch | $2.4M ARR | 20-Hour Disparity | 2h remaining | Security Operations |
| Customer E | 82 / 100 | EU Data Sovereignty Violation | $1.8M ARR | Cross-Border Transfer | Immediate Audit | Infrastructure & SecOps |
| Vendor X | 71 / 100 | Sub-processor Notification Deficit | $620k Spend | 30-Day Notice Gap | 5 days remaining | Procurement & Legal |
| Customer B | 65 / 100 | Unscheduled Penetration Testing | $950k ARR | Production Sandbox Breach | 12 hours | Security Operations |
| Customer C | 48 / 100 | Data Retention & Purge Cadence | $320k ARR | 60-Day Purge Delay | 30 days | Data Governance |
| Customer D | 22 / 100 | Standard SLA & Uptime Guarantee | $210k ARR | Fully Reconciled | Reconciled | SRE |

---

## 4. Regulatory Matrix Alignment
- **EU GDPR Art. 33 & 44-49:** Cross-border transfer safeguards & 72h supervisory reporting.
- **CERT-In Cyber Security Directions (6-Hour Rule):** Mandatory cybersecurity incident dispatch.
- **DORA (Digital Operational Resilience Act):** Financial ICT vendor risk management.
- **NIST 800-53 Rev 5 (IR-6, AC-4):** Incident monitoring and boundary protection controls.

---
*Report generated cryptographically by TRACE AI Governance System. Human counsel verification recommended.*
`;
  triggerDownload('trace_executive_risk_dossier.md', md, 'text/markdown');
  closeRiskDossierModal();
  if (typeof showTraceToast === 'function') {
    showTraceToast('Risk Dossier Exported', 'Executive briefing downloaded as trace_executive_risk_dossier.md.', 'file_download');
  } else {
    showToast('Dossier Compiled', 'Executive Risk Intelligence dossier downloaded.', 'file_download');
  }
});

// Format 2: Risk Register (CSV)
document.getElementById('export-dossier-csv-btn')?.addEventListener('click', () => {
  saveReportToTraceBackend('Risk Register', 'CSV');
  const csvRows = [
    ['Contract Name', 'Counterparty', 'Clause / Obligation', 'Risk Score', 'Risk Level', 'Financial Exposure', 'Mismatch Delta', 'Contract Owner', 'Deadline / SLA'],
    ['Customer A Enterprise Agreement', 'Customer A', 'Security Reporting Requirement Mismatch', '88 / 100', 'CRITICAL RISK', '$2.4M ARR exposure • Tier 1', 'Potential 20-Hour Obligation Gap', 'Security Operations', '2h remaining'],
    ['Customer E Master SaaS Contract', 'Customer E', 'EU Data Sovereignty & Storage Jurisdiction', '82 / 100', 'CRITICAL RISK', '$1.8M ARR exposure • Financial Services', 'Direct GDPR Cross-Border Violation', 'Infrastructure & SecOps', 'Immediate SLA Audit'],
    ['Vendor X SLA & Processing Addendum', 'Vendor X', 'Sub-processor Notification Window', '71 / 100', 'HIGH RISK', '$620k Annual Spend • Critical Infrastructure', '30-Day Notice Deficit', 'Procurement & Legal', '5 days remaining'],
    ['Customer B Enterprise License', 'Customer B', 'Continuous Audit & Penetration Access', '65 / 100', 'HIGH RISK', '$950k ARR • Healthcare Tech', 'Unscheduled Pen-Test Exposure', 'Security Operations', '12 hours'],
    ['Customer C Standard Terms', 'Customer C', 'Data Retention & Purge Cadence', '48 / 100', 'MEDIUM RISK', '$320k ARR • Retail', '60-Day Purge Delay', 'Data Governance', '30 days'],
    ['Customer D Corporate Agreement', 'Customer D', 'Standard SLA & Uptime Guarantee', '22 / 100', 'LOW RISK', '$210k ARR • Mid-market', 'Compliant (Internal SLA Exceeds Contract)', 'Site Reliability Engineering', 'Reconciled']
  ];
  const csvContent = csvRows.map(r => r.map(c => `"${c.replace(/"/g, '""')}"`).join(',')).join('\n');
  triggerDownload('trace_risk_register.csv', csvContent, 'text/csv');
  closeRiskDossierModal();
  if (typeof showTraceToast === 'function') {
    showTraceToast('Risk Register Exported', 'Downloaded trace_risk_register.csv (6 analyzed key accounts).', 'table_chart');
  } else {
    showToast('Risk Register Exported', 'Downloaded trace_risk_register.csv.', 'table_chart');
  }
});

// Format 3: Audit Matrix (JSON)
document.getElementById('export-dossier-json-btn')?.addEventListener('click', () => {
  saveReportToTraceBackend('Audit Matrix', 'JSON');
  const jsonPayload = {
    workspace: 'TRACE Enterprise Compliance Intelligence',
    engine_version: '4.8.2',
    matrix_status: 'Live Regulatory Matrix v4.8',
    exported_at: new Date().toISOString(),
    summary: {
      total_contracts_evaluated: 52,
      critical_risk_count: 2,
      high_risk_count: 4,
      medium_risk_count: 6,
      low_risk_count: 40,
      total_arr_exposure_usd: 6290000,
      frameworks_checked: ['GDPR', 'CERT-In', 'DORA', 'NIST-800', 'HIPAA', 'SOC2']
    },
    contracts: contractData
  };
  triggerDownload('trace_risk_intelligence_matrix.json', JSON.stringify(jsonPayload, null, 2), 'application/json');
  closeRiskDossierModal();
  if (typeof showTraceToast === 'function') {
    showTraceToast('Audit Matrix Exported', 'Downloaded trace_risk_intelligence_matrix.json.', 'file_download');
  } else {
    showToast('Audit Matrix Exported', 'Downloaded trace_risk_intelligence_matrix.json.', 'file_download');
  }
});

// Format 4: Printable HTML
document.getElementById('export-dossier-html-btn')?.addEventListener('click', () => {
  saveReportToTraceBackend('Printable Dossier', 'HTML');
  const htmlContent = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><title>TRACE Executive Risk Intelligence Dossier</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.5; color: #1e293b; padding: 40px; max-width: 900px; margin: auto; }
  h1 { color: #0f172a; border-bottom: 2px solid #0284c7; padding-bottom: 8px; margin-bottom: 4px; }
  .badge { display: inline-block; padding: 3px 8px; font-size: 11px; font-weight: bold; border-radius: 4px; }
  .critical { background: #fee2e2; color: #b91c1c; }
  .high { background: #ffedd5; color: #c2410c; }
  .medium { background: #fef9c3; color: #854d0e; }
  .low { background: #dcfce7; color: #15803d; }
  table { width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 13px; }
  th, td { padding: 10px 12px; border: 1px solid #e2e8f0; text-align: left; }
  th { background: #f8fafc; font-weight: 600; }
  .meta { color: #64748b; font-size: 12px; margin-bottom: 24px; }
  .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
</style>
</head>
<body>
<h1>TRACE Executive Risk Intelligence Dossier</h1>
<div class="meta">Generated: ${new Date().toUTCString()} • Scope: 52 Active Enterprise Contracts • Regulatory Matrix v4.8</div>
<h2>Executive Risk Register</h2>
<table>
<thead><tr><th>Contract</th><th>Risk Score</th><th>Tier</th><th>Exposure</th><th>SLA Mismatch Delta</th><th>Owner</th></tr></thead>
<tbody>
${Object.entries(contractData).map(([k, v]) => `
<tr>
  <td><strong>${v.name}</strong><br><small style="color:#64748b">${v.clause}</small></td>
  <td><strong>${v.riskScore}</strong></td>
  <td><span class="badge ${v.tag.includes('CRITICAL') ? 'critical' : v.tag.includes('HIGH') ? 'high' : v.tag.includes('MEDIUM') ? 'medium' : 'low'}">${v.tag}</span></td>
  <td>${v.impact}</td>
  <td>${v.mismatchDelta}</td>
  <td>${v.contractOwner}</td>
</tr>`).join('')}
</tbody>
</table>
<h2>Immediate Action Items</h2>
<div class="card">
  <strong>1. Customer A Emergency SLA Sync</strong><br>
  20-hour gap between internal SecOps 24h playbook and Customer A 4-hour mandate. Immediate CISO escalation advised.
</div>
<div class="card">
  <strong>2. Customer E GDPR Data Sovereignty Rectification</strong><br>
  Replication to Virginia AWS region breaches Frankfurt exclusive storage agreement. Enforce geo-boundary fencing.
</div>
<p style="font-size: 11px; color: #94a3b8; text-align: center; margin-top: 40px;">TRACE AI Autonomous Compliance Engine • Official Governance Export</p>
</body>
</html>`;
  triggerDownload('trace_executive_risk_dossier.html', htmlContent, 'text/html');
  closeRiskDossierModal();
  if (typeof showTraceToast === 'function') {
    showTraceToast('HTML Dossier Exported', 'Downloaded trace_executive_risk_dossier.html.', 'file_download');
  } else {
    showToast('HTML Dossier Exported', 'Downloaded trace_executive_risk_dossier.html.', 'file_download');
  }
});

// --- RISK INTELLIGENCE: RUN DEEP RECALCULATION BUTTON ---
const runDeepRecalcBtn = document.getElementById('run-deep-recalc-btn');
const runDeepRecalcIcon = document.getElementById('run-deep-recalc-icon');
const runDeepRecalcLabel = document.getElementById('run-deep-recalc-label');
const riskMatrixStatus = document.getElementById('risk-matrix-status');

if (runDeepRecalcBtn) {
  runDeepRecalcBtn.addEventListener('click', () => {
    runDeepRecalcBtn.disabled = true;
    runDeepRecalcBtn.classList.add('opacity-80', 'cursor-not-allowed');
    if (runDeepRecalcIcon) {
      runDeepRecalcIcon.textContent = 'sync';
      runDeepRecalcIcon.classList.add('animate-spin');
    }
    if (runDeepRecalcLabel) {
      runDeepRecalcLabel.textContent = 'Recalculating Matrix...';
    }

    if (typeof showTraceToast === 'function') {
      showTraceToast(
        'Deep Recalculation Started',
        'Re-evaluating 52 contracts across Regulatory Matrix v4.8...',
        'bolt',
        2200
      );
    } else {
      showToast('Deep Recalculation Started', 'Re-evaluating 52 contracts across matrix.', 'bolt');
    }

    // Visual feedback: pulse the metric cards
    const metricCards = document.querySelectorAll('#section-risk-intelligence .grid > div');
    metricCards.forEach(card => {
      card.classList.add('ring-2', 'ring-primary', 'transition-all', 'duration-500');
      setTimeout(() => card.classList.remove('ring-2', 'ring-primary'), 1200);
    });

    setTimeout(() => {
      if (riskMatrixStatus) {
        riskMatrixStatus.innerHTML = `
            <span class="w-2 h-2 rounded-full bg-primary animate-ping"></span>
            <span class="text-primary font-semibold">Live Regulatory Matrix v4.8 • Just Synchronized</span>
          `;
      }

      if (runDeepRecalcIcon) {
        runDeepRecalcIcon.classList.remove('animate-spin');
        runDeepRecalcIcon.textContent = 'check_circle';
      }
      if (runDeepRecalcLabel) {
        runDeepRecalcLabel.textContent = 'Matrix Synchronized!';
      }

      if (typeof showTraceToast === 'function') {
        showTraceToast(
          'Deep Recalculation Complete',
          'Evaluated 52 contracts against Regulatory Matrix v4.8. All 6 risk deltas validated.',
          'verified',
          4000
        );
      } else {
        showToast('Recalculation Complete', 'All 6 risk deltas validated.', 'verified');
      }

      setTimeout(() => {
        runDeepRecalcBtn.disabled = false;
        runDeepRecalcBtn.classList.remove('opacity-80', 'cursor-not-allowed');
        if (runDeepRecalcIcon) runDeepRecalcIcon.textContent = 'bolt';
        if (runDeepRecalcLabel) runDeepRecalcLabel.textContent = 'Run Deep Recalculation';
      }, 2500);
    }, 1200);
  });
}

// Filter Buttons interactivity
const filterBtns = document.querySelectorAll('#tierFilters .filter-btn');
filterBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    filterBtns.forEach(b => {
      b.classList.remove('bg-primary', 'text-on-primary', 'shadow-xs');
      b.classList.add('text-on-surface-variant');
    });
    btn.classList.add('bg-primary', 'text-on-primary', 'shadow-xs');
    btn.classList.remove('text-on-surface-variant');

    const filter = btn.getAttribute('data-filter');
    showToast('Landscape Filter Applied', `Showing ${filter.toUpperCase()} risk distribution quadrant.`, 'filter_list');
  });
});

// Search filter
document.getElementById('scatterSearch')?.addEventListener('input', (e) => {
  const val = e.target.value.toLowerCase();
  for (const key of Object.keys(contractData)) {
    if (key.toLowerCase().includes(val) && val.length > 2) {
      selectContract(key);
      break;
    }
  }
});

// ==========================================
// Script from action-center
// ==========================================
(function () {
  // --- SIMULATION SCENARIOS DATABASE ---
  const SIMULATION_SCENARIOS = {
    deadline: {
      id: 'SIM-ID: #WF-9804-Q3',
      title: 'If Deadline is Missed',
      riskTag: 'CRITICAL IMPACT',
      document: 'Customer A Master Agreement',
      documentMeta: 'Effective: 01 Sep 2025 • Tier 1 Strategic',
      clause: 'Security Incident Reporting (4 Hours)',
      clauseMeta: 'Section 3.2 • Trigger condition: Tier-1 Breach discovery',
      trigger: 'Deadline missed by Security Ops',
      triggerMeta: 'Simulated delay: +2 hours past contract SLA threshold',
      affectedContracts: '27',
      affectedCascade: '+14 cascading',
      potentialConflicts: '8',
      priorityReviews: '5',
      unaffectedDocs: '12',
      totalRisk: 'HIGH',
      riskScore: 'Score: 84/100',
      exposureSummary: 'Estimated Downstream Impact: $4,200,000 across 27 cascading contracts',
      shareUrl: 'https://trace.internal/simulations/WF-9804-Q3?scenario=deadline'
    },
    policy: {
      id: 'SIM-ID: #WF-9805-POL',
      title: 'If Policy Changed',
      riskTag: 'ELEVATED EXPOSURE',
      document: 'Enterprise Security Policy POL-221',
      documentMeta: 'Approved: 14 Aug 2026 • Enterprise Standard',
      clause: 'Incident Notification Standard (24 Hours)',
      clauseMeta: 'Section 5.1 • Discrepancy with 8 strategic contracts',
      trigger: 'Policy threshold relaxed internally',
      triggerMeta: 'Simulated variance: 24h internal vs 4h contractual obligation',
      affectedContracts: '18',
      affectedCascade: '+9 cascading',
      potentialConflicts: '12',
      priorityReviews: '3',
      unaffectedDocs: '21',
      totalRisk: 'MEDIUM',
      riskScore: 'Score: 68/100',
      exposureSummary: 'Estimated Downstream Impact: $2,850,000 across 18 cascading contracts',
      shareUrl: 'https://trace.internal/simulations/WF-9805-POL?scenario=policy'
    },
    contract: {
      id: 'SIM-ID: #WF-9806-CON',
      title: 'If New Contract Added',
      riskTag: 'HIGH VOLATILITY',
      document: 'Tier-1 FinTech Global Master Agreement',
      documentMeta: 'Proposed: Oct 2026 • High-Liability Tier',
      clause: 'Continuous 99.99% Availability & Real-Time Audit',
      clauseMeta: 'Section 11.4 • Strict zero-downtime liquidated damages',
      trigger: 'Onboarded without DR multi-region warm standby',
      triggerMeta: 'Simulated infrastructure latency mismatch',
      affectedContracts: '34',
      affectedCascade: '+19 cascading',
      potentialConflicts: '15',
      priorityReviews: '9',
      unaffectedDocs: '7',
      totalRisk: 'CRITICAL',
      riskScore: 'Score: 92/100',
      exposureSummary: 'Estimated Downstream Impact: $6,500,000 across 34 cascading contracts',
      shareUrl: 'https://trace.internal/simulations/WF-9806-CON?scenario=contract'
    },
    requirement: {
      id: 'SIM-ID: #WF-9807-REQ',
      title: 'If Requirement Modified',
      riskTag: 'REGULATORY BREACH',
      document: 'Customer E Master SaaS Contract',
      documentMeta: 'Jurisdiction: Frankfurt AWS • Financial Regulatory',
      clause: 'EU Data Sovereignty & Storage Jurisdiction',
      clauseMeta: 'GDPR Chapter V • Cross-border transfer prohibition',
      trigger: 'Automated Snapshot Mirror to US Region',
      triggerMeta: 'Simulated asynchronous replication violation',
      affectedContracts: '12',
      affectedCascade: '+6 cascading',
      potentialConflicts: '4',
      priorityReviews: '6',
      unaffectedDocs: '36',
      totalRisk: 'CRITICAL',
      riskScore: 'Score: 89/100',
      exposureSummary: 'Estimated Downstream Impact: $3,100,000 across 12 cascading contracts',
      shareUrl: 'https://trace.internal/simulations/WF-9807-REQ?scenario=requirement'
    }
  };

  let activeScenarioKey = 'deadline';

  function applyScenario(key) {
    const sc = SIMULATION_SCENARIOS[key];
    if (!sc) return;
    activeScenarioKey = key;

    const simScenarioId = document.getElementById('sim-scenario-id');
    const simParamDoc = document.getElementById('sim-param-doc');
    const simParamDocMeta = document.getElementById('sim-param-doc-meta');
    const simParamClause = document.getElementById('sim-param-clause');
    const simParamClauseMeta = document.getElementById('sim-param-clause-meta');
    const simParamTrigger = document.getElementById('sim-param-trigger');
    const simParamTriggerMeta = document.getElementById('sim-param-trigger-meta');

    if (simScenarioId) simScenarioId.textContent = sc.id;
    if (simParamDoc) simParamDoc.textContent = sc.document;
    if (simParamDocMeta) simParamDocMeta.textContent = sc.documentMeta;
    if (simParamClause) simParamClause.textContent = sc.clause;
    if (simParamClauseMeta) simParamClauseMeta.textContent = sc.clauseMeta;
    if (simParamTrigger) simParamTrigger.textContent = sc.trigger;
    if (simParamTriggerMeta) simParamTriggerMeta.textContent = sc.triggerMeta;

    // Update summary metrics
    const mAffected = document.getElementById('sim-metric-affected');
    const mCascade = document.getElementById('sim-metric-affected-cascade');
    const mConflicts = document.getElementById('sim-metric-conflicts');
    const mPriority = document.getElementById('sim-metric-priority');
    const mUnaffected = document.getElementById('sim-metric-unaffected');
    const mRisk = document.getElementById('sim-metric-risk');
    const mRiskScore = document.getElementById('sim-metric-risk-score');

    if (mAffected) mAffected.textContent = sc.affectedContracts;
    if (mCascade) mCascade.textContent = sc.affectedCascade;
    if (mConflicts) mConflicts.textContent = sc.potentialConflicts;
    if (mPriority) mPriority.textContent = sc.priorityReviews;
    if (mUnaffected) mUnaffected.textContent = sc.unaffectedDocs;
    if (mRisk) mRisk.textContent = sc.totalRisk;
    if (mRiskScore) mRiskScore.textContent = sc.riskScore;
  }

  // 1. Scenario Selector Button Switching
  const scenarioButtons = document.querySelectorAll('.scenario-btn');
  scenarioButtons.forEach(button => {
    button.addEventListener('click', () => {
      scenarioButtons.forEach(btn => {
        btn.classList.remove('bg-primary', 'text-on-primary');
        btn.classList.add('bg-surface-container', 'text-on-surface-variant');
        const indicator = btn.querySelector('span:first-child');
        if (indicator) {
          indicator.className = 'w-2 h-2 rounded-full bg-outline-variant';
        }
      });

      button.classList.remove('bg-surface-container', 'text-on-surface-variant');
      button.classList.add('bg-primary', 'text-on-primary');
      const activeIndicator = button.querySelector('span:first-child');
      if (activeIndicator) {
        activeIndicator.className = 'w-2 h-2 rounded-full bg-primary-fixed';
      }

      const scKey = button.getAttribute('data-scenario') || 'deadline';
      applyScenario(scKey);

      const sc = SIMULATION_SCENARIOS[scKey];
      if (typeof showTraceToast === 'function') {
        showTraceToast('Scenario Model Loaded', `Active: ${sc?.title || scKey}`, 'tune', 2000);
      }
    });
  });

  // 2. Countdown Timer Simulator
  let totalSeconds = (1 * 3600) + (38 * 60) + 42;
  const timerDisplay = document.getElementById('countdown-timer');

  if (timerDisplay) {
    setInterval(() => {
      if (totalSeconds > 0) {
        totalSeconds--;
        const hours = Math.floor(totalSeconds / 3600);
        const minutes = Math.floor((totalSeconds % 3600) / 60);
        const seconds = totalSeconds % 60;
        timerDisplay.textContent =
          String(hours).padStart(2, '0') + 'h ' +
          String(minutes).padStart(2, '0') + 'm ' +
          String(seconds).padStart(2, '0') + 's';
      }
    }, 1000);
  }

  // 3. Dispatch Alert Action Simulation
  const dispatchBtn = document.getElementById('dispatch-alert-btn');
  if (dispatchBtn) {
    dispatchBtn.addEventListener('click', () => {
      const originalHtml = dispatchBtn.innerHTML;
      dispatchBtn.innerHTML = '<span class="material-symbols-outlined text-[20px] animate-spin">refresh</span><span>Transmitting Alert...</span>';
      dispatchBtn.classList.add('opacity-90');

      setTimeout(() => {
        dispatchBtn.innerHTML = '<span class="material-symbols-outlined text-[20px]">check_circle</span><span>Alert Dispatched to SecOps</span>';
        dispatchBtn.classList.remove('bg-primary', 'hover:bg-primary-container');
        dispatchBtn.classList.add('bg-primary-container');

        setTimeout(() => {
          dispatchBtn.innerHTML = originalHtml;
          dispatchBtn.classList.add('bg-primary', 'hover:bg-primary-container');
          dispatchBtn.classList.remove('bg-primary-container', 'opacity-90');
        }, 4000);
      }, 1200);
    });
  }

  // 4. Re-run Simulation Execution & Sequential Cascade Animation
  const rerunBtn = document.getElementById('run-simulation-btn');
  const rerunIcon = document.getElementById('run-simulation-icon');
  const rerunLabel = document.getElementById('run-simulation-label');

  if (rerunBtn) {
    rerunBtn.addEventListener('click', () => {
      const sc = SIMULATION_SCENARIOS[activeScenarioKey] || SIMULATION_SCENARIOS['deadline'];

      // Button running state
      rerunBtn.disabled = true;
      rerunBtn.classList.add('opacity-80', 'cursor-not-allowed');
      if (rerunIcon) {
        rerunIcon.textContent = 'sync';
        rerunIcon.classList.add('animate-spin');
      }
      if (rerunLabel) {
        rerunLabel.textContent = 'Simulating Impact Chain...';
      }

      if (typeof showTraceToast === 'function') {
        showTraceToast(
          'Simulation Running',
          `Propagating causal chain across 6 downstream impact nodes for "${sc.title}"...`,
          'play_arrow',
          2200
        );
      }

      // Sequential highlight ripple through the 6 cascade cards
      const cascadeGrid = document.getElementById('simulation-cascade-grid');
      const nodes = cascadeGrid ? Array.from(cascadeGrid.children) : [];
      nodes.forEach((node, idx) => {
        setTimeout(() => {
          node.classList.add('ring-2', 'ring-primary', 'bg-secondary-container/20', 'scale-[1.02]', 'shadow-md', 'transition-all', 'duration-300');
          setTimeout(() => {
            node.classList.remove('ring-2', 'ring-primary', 'bg-secondary-container/20', 'scale-[1.02]', 'shadow-md');
          }, 600);
        }, idx * 160);
      });

      // Animate summary metrics grid
      const summaryGrid = document.getElementById('sim-summary-metrics-grid');
      if (summaryGrid) {
        summaryGrid.classList.add('animate-pulse');
        setTimeout(() => summaryGrid.classList.remove('animate-pulse'), 1200);
      }

      setTimeout(() => {
        // Update timestamp note
        const timeEl = document.getElementById('sim-metrics-timestamp');
        if (timeEl) {
          const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
          timeEl.innerHTML = `Evaluated against 52 total active customer &amp; vendor agreements • <span class="text-primary font-semibold">Simulated at ${now}</span>`;
        }

        // Restore button
        rerunBtn.disabled = false;
        rerunBtn.classList.remove('opacity-80', 'cursor-not-allowed');
        if (rerunIcon) {
          rerunIcon.classList.remove('animate-spin');
          rerunIcon.textContent = 'play_arrow';
        }
        if (rerunLabel) {
          rerunLabel.textContent = 'Re-run Simulation';
        }

        if (typeof showTraceToast === 'function') {
          showTraceToast(
            'Simulation Complete',
            `Cascade modeled across 6 nodes. Exposure: ${sc.exposureSummary.split(':')[1] || '$4.2M'}.`,
            'analytics',
            4000
          );
        }
      }, 1400);
    });
  }

  // 5. Share Scenario Modal & Deep Link Handlers
  const shareScenarioModal = document.getElementById('share-scenario-modal');
  const openShareScenarioBtn = document.getElementById('share-scenario-btn');
  const closeShareScenarioBtn = document.getElementById('close-share-scenario-modal-btn');
  const cancelShareScenarioBtn = document.getElementById('cancel-share-scenario-modal-btn');
  const copyScenarioLinkBtn = document.getElementById('copy-scenario-link-btn');
  const shareScenarioUrlInput = document.getElementById('share-scenario-url-input');

  function openShareScenarioModal() {
    if (!shareScenarioModal) return;
    const sc = SIMULATION_SCENARIOS[activeScenarioKey] || SIMULATION_SCENARIOS['deadline'];

    const modalId = document.getElementById('share-scenario-modal-id');
    const modalName = document.getElementById('share-modal-scenario-name');
    const modalRisk = document.getElementById('share-modal-risk-tag');
    const modalDoc = document.getElementById('share-modal-target-doc');
    const modalExposure = document.getElementById('share-modal-exposure-summary');

    if (modalId) modalId.textContent = sc.id;
    if (modalName) modalName.textContent = sc.title;
    if (modalRisk) modalRisk.textContent = sc.riskTag;
    if (modalDoc) modalDoc.textContent = `Target: ${sc.document} • ${sc.clause}`;
    if (modalExposure) modalExposure.textContent = sc.exposureSummary;
    if (shareScenarioUrlInput) shareScenarioUrlInput.value = sc.shareUrl;

    shareScenarioModal.classList.remove('hidden');
    shareScenarioModal.classList.add('flex');
  }

  function closeShareScenarioModal() {
    if (shareScenarioModal) {
      shareScenarioModal.classList.add('hidden');
      shareScenarioModal.classList.remove('flex');
    }
  }

  if (openShareScenarioBtn) openShareScenarioBtn.addEventListener('click', openShareScenarioModal);
  if (closeShareScenarioBtn) closeShareScenarioBtn.addEventListener('click', closeShareScenarioModal);
  if (cancelShareScenarioBtn) cancelShareScenarioBtn.addEventListener('click', closeShareScenarioModal);
  if (shareScenarioModal) {
    shareScenarioModal.addEventListener('click', (e) => {
      if (e.target === shareScenarioModal) closeShareScenarioModal();
    });
  }

  // Copy Link handler with visual checkmark feedback
  if (copyScenarioLinkBtn && shareScenarioUrlInput) {
    copyScenarioLinkBtn.addEventListener('click', () => {
      const url = shareScenarioUrlInput.value;
      const copyText = document.getElementById('copy-scenario-link-text');
      const copyIcon = document.getElementById('copy-scenario-link-icon');

      const onSuccess = () => {
        if (copyText) copyText.textContent = 'Copied!';
        if (copyIcon) copyIcon.textContent = 'check';
        if (typeof showTraceToast === 'function') {
          showTraceToast('Link Copied to Clipboard', url, 'content_copy');
        }
        setTimeout(() => {
          if (copyText) copyText.textContent = 'Copy Link';
          if (copyIcon) copyIcon.textContent = 'content_copy';
        }, 2000);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url).then(onSuccess).catch(() => {
          shareScenarioUrlInput.select();
          document.execCommand('copy');
          onSuccess();
        });
      } else {
        shareScenarioUrlInput.select();
        document.execCommand('copy');
        onSuccess();
      }
    });
  }

  // Export Scenario JSON
  document.getElementById('share-export-spec-btn')?.addEventListener('click', () => {
    const sc = SIMULATION_SCENARIOS[activeScenarioKey] || SIMULATION_SCENARIOS['deadline'];
    const payload = {
      simulation_id: sc.id,
      model_title: sc.title,
      exported_at: new Date().toISOString(),
      target_counterparty: sc.document,
      target_clause: sc.clause,
      simulated_trigger: sc.trigger,
      modeled_impact: {
        affected_contracts: sc.affectedContracts,
        cascading_impact: sc.affectedCascade,
        potential_conflicts: sc.potentialConflicts,
        high_priority_reviews: sc.priorityReviews,
        unaffected_documents: sc.unaffectedDocs,
        total_risk_exposure: sc.totalRisk,
        risk_score: sc.riskScore,
        estimated_financial_exposure: sc.exposureSummary
      },
      deep_link: sc.shareUrl
    };
    triggerDownload(`trace_scenario_${activeScenarioKey}.json`, JSON.stringify(payload, null, 2), 'application/json');
    closeShareScenarioModal();
    if (typeof showTraceToast === 'function') {
      showTraceToast('Scenario Exported', `Downloaded trace_scenario_${activeScenarioKey}.json.`, 'file_download');
    }
  });

  // Dispatch to SecOps Slack
  document.getElementById('share-dispatch-slack-btn')?.addEventListener('click', () => {
    const sc = SIMULATION_SCENARIOS[activeScenarioKey] || SIMULATION_SCENARIOS['deadline'];
    closeShareScenarioModal();
    if (typeof showTraceToast === 'function') {
      showTraceToast('Dispatched to SecOps', `Interactive brief for ${sc.id} transmitted to #secops-governance webhook.`, 'campaign', 4500);
    }
  });

  // 6. Export What-If Report (PDF / Markdown)
  document.getElementById('export-report-btn')?.addEventListener('click', () => {
    const sc = SIMULATION_SCENARIOS[activeScenarioKey] || SIMULATION_SCENARIOS['deadline'];
    const reportMd = `# TRACE Predictive Simulation Report: What-If Impact Analysis
**Simulation ID:** ${sc.id}  
**Generated:** ${new Date().toUTCString()}  
**Scenario Model:** ${sc.title}  
**Classification:** RESTRICTED // GOVERNANCE RISK BRIEF

---

## 1. Simulated Causal Event
- **Target Document:** ${sc.document}
- **Governing Clause:** ${sc.clause}
- **Trigger Event:** ${sc.trigger}
- **Trigger Metric:** ${sc.triggerMeta}

---

## 2. Downstream Impact Propagation
- **Node 01 (Trigger):** 4-Hour Reporting Window elapsed without client dispatch. (Simulated 100% Probability)
- **Node 02 (Contractual Breach):** Section 3.2 Protocol default. (94% Breach Risk)
- **Node 03 (Notification Lag):** Key counterparty security executives unnotified beyond SLA window. (+120m lag)
- **Node 04 (Penalty Invocation):** Clause 9.4 15% monthly service credit exposure triggered. (88% Likely)
- **Node 05 (Financial Exposure):** Estimated ~$120,000 credit plus mandatory third-party forensic audit.
- **Node 06 (C-Level Escalation):** Automated escalation to Client CISO & VP Governance. (79% Likely)

---

## 3. Enterprise Summary Metrics
- **Affected Contracts:** ${sc.affectedContracts} (${sc.affectedCascade})
- **Potential Conflicts:** ${sc.potentialConflicts} Policy Mismatches
- **High-Priority Reviews:** ${sc.priorityReviews} Immediate Sign-Offs Required
- **Unaffected Bilateral Agreements:** ${sc.unaffectedDocs} Safe
- **Total Portfolio Risk Exposure:** ${sc.totalRisk} (${sc.riskScore})
- **Estimated Net Downstream Liability:** ${sc.exposureSummary}

---
*Report certified by TRACE Autonomous AI Risk Intelligence.*
`;
    triggerDownload(`trace_what_if_impact_report_${activeScenarioKey}.md`, reportMd, 'text/markdown');
    if (typeof showTraceToast === 'function') {
      showTraceToast('Simulation Report Exported', `Downloaded trace_what_if_impact_report_${activeScenarioKey}.md.`, 'file_download');
    }
  });

  // 7. Open in Knowledge Graph button
  document.getElementById('open-graph-btn')?.addEventListener('click', () => {
    const nav = Array.from(document.querySelectorAll('aside nav a[data-path]'))
      .find(link => link.getAttribute('data-path') === 'knowledge-graph');
    if (nav) {
      nav.click();
      if (typeof showTraceToast === 'function') {
        showTraceToast('Graph Canvas Anchored', 'Focused on Customer A Master Agreement & OBL-882.', 'hub');
      }
    }
  });

  // 8. Assign Fallback Reviewer
  document.getElementById('assign-reviewer-btn')?.addEventListener('click', () => {
    const modal = document.getElementById('assign-fallback-reviewer-modal');
    if (modal) {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }
  });
})();

// ==========================================
// ASSIGN FALLBACK REVIEWER MODAL LOGIC
// ==========================================
(function initAssignReviewerModal() {
  const modal = document.getElementById('assign-fallback-reviewer-modal');
  const closeBtn = document.getElementById('close-assign-reviewer-modal-btn');
  const cancelBtn = document.getElementById('cancel-assign-reviewer-btn');
  const confirmBtn = document.getElementById('confirm-assign-reviewer-btn');
  const confirmLabel = document.getElementById('assign-reviewer-btn-label');

  function closeModal() {
    if (!modal) return;
    modal.classList.add('hidden');
    modal.classList.remove('flex');
    // Reset confirm button state
    if (confirmBtn) {
      confirmBtn.disabled = false;
      confirmBtn.classList.remove('opacity-75', 'cursor-not-allowed');
    }
    if (confirmLabel) confirmLabel.textContent = 'Assign Reviewer';
  }

  if (closeBtn) closeBtn.addEventListener('click', closeModal);
  if (cancelBtn) cancelBtn.addEventListener('click', closeModal);

  // Close on backdrop click
  if (modal) {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
  }

  if (confirmBtn) {
    confirmBtn.addEventListener('click', () => {
      const selected = document.querySelector('input[name="fallback-reviewer"]:checked');
      if (!selected) {
        if (typeof showTraceToast === 'function') {
          showTraceToast('No Reviewer Selected', 'Please select a fallback reviewer before confirming.', 'error', 3000);
        }
        return;
      }
      const reviewer = selected.value;
      const note = document.getElementById('reviewer-note')?.value?.trim();

      // Loading state
      confirmBtn.disabled = true;
      confirmBtn.classList.add('opacity-75', 'cursor-not-allowed');
      if (confirmLabel) confirmLabel.textContent = 'Assigning...';

      setTimeout(() => {
        closeModal();
        if (typeof showTraceToast === 'function') {
          showTraceToast(
            'Fallback Reviewer Assigned',
            `${reviewer} has been designated as the fallback reviewer for FIND-1024.${note ? ' Note: ' + note : ''}`,
            'person_check',
            5000
          );
        }
      }, 900);
    });
  }
})();

// Interaction Logic
document.addEventListener('DOMContentLoaded', () => {
  // --- Dropdowns ---
  const notifBtn = document.getElementById('notifications-btn');
  const notifDrop = document.getElementById('notifications-dropdown');
  const profileBtn = document.getElementById('profile-btn');
  const profileDrop = document.getElementById('profile-dropdown');

  function toggleDropdown(drop) {
    if (drop.classList.contains('hidden')) {
      drop.classList.remove('hidden');
    } else {
      drop.classList.add('hidden');
    }
  }

  if (notifBtn && notifDrop) {
    notifBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (profileDrop) profileDrop.classList.add('hidden');
      toggleDropdown(notifDrop);
    });
  }

  if (profileBtn && profileDrop) {
    profileBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (notifDrop) notifDrop.classList.add('hidden');
      toggleDropdown(profileDrop);
    });
  }

  // Close dropdowns when clicking outside
  document.addEventListener('click', (e) => {
    if (notifDrop && !notifBtn.contains(e.target) && !notifDrop.contains(e.target)) {
      notifDrop.classList.add('hidden');
    }
    if (profileDrop && !profileBtn.contains(e.target) && !profileDrop.contains(e.target)) {
      profileDrop.classList.add('hidden');
    }
  });

  // --- File Upload ---
  const fileInput = document.getElementById('file-upload-input');
  const uploadDocBtn = document.getElementById('upload-doc-btn');
  const traceAttachBtn = document.getElementById('trace-attach-btn');
  const dropZone = document.getElementById('drop-zone');
  const startSimulateBtn = document.getElementById('start-simulate-upload-btn');
  const uploadModal = document.getElementById('upload-modal');

  if (fileInput) {
    // Trigger file input click from buttons
    if (uploadDocBtn) {
      uploadDocBtn.addEventListener('click', () => {
        fileInput.click();
      });
    }
    if (traceAttachBtn) {
      traceAttachBtn.addEventListener('click', () => {
        fileInput.click();
      });
    }
    if (dropZone) {
      dropZone.addEventListener('click', () => {
        fileInput.click();
      });
    }

    // Handle file selection
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files.length > 0) {
        const fileNames = Array.from(e.target.files).map(f => f.name).join(', ');
        window.traceUploadFiles?.(Array.from(e.target.files));

        // If the upload modal is currently visible, update the simulate button text instead of alerting
        if (uploadModal && !uploadModal.classList.contains('hidden') && startSimulateBtn) {
          startSimulateBtn.innerText = 'Simulate Upload: "' + fileNames + '"';
          // Optional: update the dropzone text as well
          const dropZoneText = dropZone.querySelector('p.font-title-md');
          if (dropZoneText) {
            dropZoneText.innerText = fileNames;
          }
        } else {
          alert('Successfully selected files:\n' + fileNames + '\n\n(This is a frontend mock, no files were actually uploaded to a server.)');
        }

        // Reset input so the same file can be selected again
        e.target.value = '';
      }
    });
  }

  // --- TRACE Chat Assistant Send Handler ---
  const traceInput = document.getElementById('trace-input');
  const traceSendBtn = document.getElementById('trace-send-btn');
  const traceMessages = document.getElementById('trace-messages');

  function sendTraceMessage() {
    if (!traceInput || !traceMessages) return;
    const text = traceInput.value.trim();
    if (!text) return;

    // Append user message
    const userMsg = document.createElement('div');
    userMsg.className = 'flex items-end gap-3 self-end flex-row-reverse';
    userMsg.innerHTML = `
          <div class="w-8 h-8 rounded-full bg-secondary-container text-primary flex items-center justify-center shrink-0 font-title-sm text-title-sm font-bold">JD</div>
          <div class="max-w-[70%] bg-primary-container text-on-primary rounded-2xl rounded-tr-sm px-4 py-3 shadow-sm">
            <p class="font-body-md text-body-md">${text.replace(/</g, '&lt;').replace(/>/g, '&gt;')}</p>
          </div>
        `;
    traceMessages.appendChild(userMsg);
    traceInput.value = '';

    // Auto-scroll
    traceMessages.scrollTop = traceMessages.scrollHeight;

    // The integration layer replaces the mock response with the live
    // copilot endpoint when the backend is available.
    if (window.traceCopilotResponse) {
      window.traceCopilotResponse(text, traceMessages);
      return;
    }

    // Simulate AI response
    setTimeout(() => {
      const aiMsg = document.createElement('div');
      aiMsg.className = 'flex items-end gap-3 self-start';
      aiMsg.innerHTML = `
              <div class="w-8 h-8 rounded-full bg-secondary-container text-primary flex items-center justify-center shrink-0">
                <span class="material-symbols-outlined text-[16px]">auto_awesome</span>
              </div>
              <div class="max-w-[80%] flex flex-col gap-2">
                <div class="bg-surface-container-lowest rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm border border-outline-variant/30">
                  <p class="font-body-md text-body-md text-on-surface mb-2">Analysis complete for: <em>"${text.replace(/</g, '&lt;').replace(/>/g, '&gt;')}"</em></p>
                  <p class="font-body-sm text-body-sm text-on-surface-variant">TRACE verified 12 active contracts and 8 internal policy standards. No unaddressed compliance gaps found for this query beyond the flagged 4-hour SecOps reporting threshold in Customer A.</p>
                  <div class="flex items-center gap-4 mt-3 pt-3 border-t border-outline-variant/20 font-code-sm text-code-sm">
                    <span>Confidence: <strong class="text-primary">96%</strong></span>
                    <span>Status: <strong class="text-primary">Verified Compliant</strong></span>
                  </div>
                </div>
              </div>
            `;
      traceMessages.appendChild(aiMsg);
      traceMessages.scrollTop = traceMessages.scrollHeight;
    }, 500);
  }

  traceSendBtn?.addEventListener('click', sendTraceMessage);
  traceInput?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      sendTraceMessage();
    }
  });
});

// ==========================================
// TRACE live API integration
// ==========================================
// The supplied design is intentionally a static SPA. These adapters keep its
// visual language and interaction model while replacing mock-only data with
// the existing TRACE API wherever the backend exposes a matching resource.
(function initTraceLiveIntegration() {
  const configuredApi = new URLSearchParams(window.location.search).get('api');
  const API_BASE = (window.TRACE_API_URL || configuredApi || '').replace(/\/$/, '');

  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  async function request(path, options = {}) {
    const isFormData = options.body instanceof FormData;
    const isUrlEncoded = options.body instanceof URLSearchParams;
    const headers = { ...(!isFormData && !isUrlEncoded ? { 'Content-Type': 'application/json' } : {}), ...(isUrlEncoded ? { 'Content-Type': 'application/x-www-form-urlencoded' } : {}), ...(options.headers || {}) };
    if (!headers.Authorization) {
      try {
        const token = window.parent !== window && window.parent.TRACE_getAuthToken
          ? await window.parent.TRACE_getAuthToken()
          : window.localStorage.getItem('trace_token');
        if (token) headers.Authorization = `Bearer ${token}`;
      } catch (_) { }
    }
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
    });
    if (!response.ok) {
      let detail = '';
      try {
        const contentType = response.headers.get('content-type') || '';
        if (contentType.includes('application/json')) {
          const errData = await response.json();
          detail = errData.detail || errData.message || JSON.stringify(errData);
        } else {
          const raw = await response.text();
          if (response.status === 404 || raw.includes('page could not be found') || raw.includes('__next') || raw.includes('<!DOCTYPE') || raw.includes('notFound')) {
            detail = 'Backend API endpoint not found (HTTP 404). In your Vercel frontend project settings, ensure BACKEND_API_URL is set to your deployed FastAPI backend URL (e.g. https://<backend-project>.vercel.app).';
          } else {
            detail = raw.slice(0, 250);
          }
        }
      } catch (_) {
        detail = `HTTP ${response.status} ${response.statusText}`;
      }
      throw new Error(detail || `TRACE API request failed (${response.status})`);
    }
    return response.json();
  }
  window.traceApiRequest = request;

  function ensurePanel(sectionId, panelId) {
    const section = document.getElementById(sectionId);
    if (!section) return null;
    let panel = document.getElementById(panelId);
    if (!panel) {
      panel = document.createElement('section');
      panel.id = panelId;
      panel.className = 'mb-6 rounded-xl bg-surface-container-lowest border border-outline-variant/40 shadow-sm p-5';
      const host = section.firstElementChild || section;
      host.insertBefore(panel, host.firstElementChild);
    }
    return panel;
  }

  function renderDashboard(overview) {
    const panel = ensurePanel('section-dashboard', 'trace-live-dashboard-panel');
    if (!panel || !overview) return;
    const kpis = overview.kpis || {};
    const risk = overview.risk_distribution || {};
    const findings = overview.priority_findings || [];
    const metrics = [
      ['Documents', kpis.total_documents ?? 0, 'Contracts, policies & regulations'],
      ['Obligations', kpis.total_obligations ?? 0, 'Extracted from source evidence'],
      ['Active conflicts', kpis.total_conflicts ?? 0, 'Evidence-backed review queue'],
      ['High-risk issues', kpis.high_risk_count ?? 0, 'Requires analyst action'],
      ['Regulatory changes', kpis.regulatory_changes_count ?? 0, 'Monitored authority updates'],
      ['Affected contracts', kpis.affected_contracts_count ?? 0, 'Impact traversal scope'],
    ];
    panel.innerHTML = `
          <div class="flex flex-col gap-4">
            <div class="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
              <div><div class="font-code-sm text-code-sm uppercase tracking-wider text-primary">Live API workspace</div>
              <h2 class="font-title-lg text-title-lg text-on-surface font-semibold mt-1">TRACE operational snapshot</h2>
              <p class="font-body-sm text-body-sm text-on-surface-variant">Synchronized from the active backend workspace${overview.updated_at ? ` · ${escapeHtml(new Date(overview.updated_at).toLocaleTimeString())}` : ''}.</p></div>
              <span class="inline-flex items-center gap-2 self-start rounded-full bg-secondary-container px-3 py-1 font-code-sm text-code-sm text-primary"><span class="h-2 w-2 rounded-full bg-primary"></span>Live</span>
            </div>
            <div class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
              ${metrics.map(([label, value, caption]) => `<div class="rounded-lg bg-surface-container-low p-3"><div class="font-body-sm text-body-sm text-on-surface-variant">${label}</div><div class="font-headline-md text-headline-md text-primary font-semibold mt-1">${escapeHtml(value)}</div><div class="font-code-sm text-code-sm text-on-surface-variant mt-1">${caption}</div></div>`).join('')}
            </div>
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div class="rounded-lg border border-outline-variant/30 p-4"><div class="font-title-sm text-title-sm text-on-surface font-semibold mb-3">Risk distribution</div><div class="grid grid-cols-4 gap-2">${['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(level => `<div class="rounded-md bg-surface-container-low p-2 text-center"><div class="font-code-sm text-code-sm text-on-surface-variant">${level}</div><div class="font-title-lg text-title-lg text-on-surface font-semibold">${escapeHtml(risk[level] ?? 0)}</div></div>`).join('')}</div></div>
              <div class="rounded-lg border border-outline-variant/30 p-4"><div class="font-title-sm text-title-sm text-on-surface font-semibold mb-3">Priority findings</div><div class="flex flex-col gap-2">${findings.slice(0, 3).map(item => `<button type="button" data-live-finding="${escapeHtml(item.reference || item.id)}" class="text-left rounded-md bg-surface-container-low px-3 py-2 hover:bg-secondary-container transition-colors"><span class="font-code-sm text-code-sm text-error">${escapeHtml(item.priority || 'REVIEW')}</span><span class="font-body-sm text-body-sm text-on-surface ml-2">${escapeHtml(item.title)}</span></button>`).join('') || '<span class="font-body-sm text-body-sm text-on-surface-variant">No priority findings are currently available.</span>'}</div></div>
            </div>
          </div>`;
    panel.querySelectorAll('[data-live-finding]').forEach(button => button.addEventListener('click', () => {
      const nav = document.querySelector('aside nav a[data-path="findings"]');
      if (nav) nav.click();
      if (typeof openFindingDetail === 'function') openFindingDetail(button.getAttribute('data-live-finding'));
    }));
  }

  function renderDocuments(documents) {
    const panel = ensurePanel('section-documents', 'trace-live-documents-panel');
    if (!panel) return;
    panel.innerHTML = `<div class="flex flex-col gap-3"><div class="flex items-center justify-between gap-3"><div><div class="font-code-sm text-code-sm uppercase tracking-wider text-primary">Live repository</div><h2 class="font-title-lg text-title-lg text-on-surface font-semibold mt-1">Connected document inventory</h2></div><span class="font-code-sm text-code-sm text-on-surface-variant">${documents.length} records</span></div><div class="overflow-x-auto"><table class="w-full text-left font-body-sm text-body-sm"><thead><tr class="border-b border-outline-variant/30 text-on-surface-variant"><th class="py-2 pr-4">Document</th><th class="py-2 pr-4">Type</th><th class="py-2 pr-4">Status</th><th class="py-2">Source</th></tr></thead><tbody>${documents.slice(0, 12).map(doc => `<tr class="border-b border-outline-variant/20"><td class="py-2 pr-4"><div class="font-title-sm text-title-sm text-on-surface">${escapeHtml(doc.title || doc.filename)}</div><div class="font-code-sm text-code-sm text-on-surface-variant">${escapeHtml(doc.filename || '')}</div></td><td class="py-2 pr-4 text-on-surface-variant">${escapeHtml(doc.document_type || 'OTHER')}</td><td class="py-2 pr-4"><span class="rounded-full bg-secondary-container px-2 py-1 font-code-sm text-code-sm text-primary">${escapeHtml(doc.processing_status || doc.status || 'READY')}</span></td><td class="py-2 text-on-surface-variant">${escapeHtml(doc.source_connector || 'TRACE workspace')}</td></tr>`).join('') || '<tr><td colspan="4" class="py-6 text-center text-on-surface-variant">No documents found.</td></tr>'}</tbody></table></div></div>`;
  }

  function renderFindings(findings) {
    const panel = ensurePanel('section-findings', 'trace-live-findings-panel');
    if (!panel) return;
    panel.innerHTML = `<div class="flex flex-col gap-3"><div class="flex items-center justify-between gap-3"><div><div class="font-code-sm text-code-sm uppercase tracking-wider text-primary">Evidence-backed review queue</div><h2 class="font-title-lg text-title-lg text-on-surface font-semibold mt-1">Live findings from TRACE</h2></div><span class="font-code-sm text-code-sm text-on-surface-variant">${findings.length} records</span></div><div class="overflow-x-auto"><table class="w-full text-left font-body-sm text-body-sm"><thead><tr class="border-b border-outline-variant/30 text-on-surface-variant"><th class="py-2 pr-4">Finding</th><th class="py-2 pr-4">Domain</th><th class="py-2 pr-4">Risk</th><th class="py-2">Status</th></tr></thead><tbody>${findings.slice(0, 12).map(item => `<tr class="border-b border-outline-variant/20"><td class="py-2 pr-4"><button type="button" data-live-finding="${escapeHtml(item.reference || item.id)}" class="text-left hover:underline"><div class="font-code-sm text-code-sm text-primary">${escapeHtml(item.reference || item.id)}</div><div class="font-title-sm text-title-sm text-on-surface mt-1">${escapeHtml(item.title)}</div></button></td><td class="py-2 pr-4 text-on-surface-variant">${escapeHtml(item.legal_domain || 'REVIEW')}</td><td class="py-2 pr-4"><span class="font-code-sm text-code-sm ${item.priority === 'CRITICAL' ? 'text-error' : 'text-primary'}">${escapeHtml(item.risk_score ?? 0)}/100</span></td><td class="py-2 text-on-surface-variant">${escapeHtml(item.status || 'DETECTED')}</td></tr>`).join('') || '<tr><td colspan="4" class="py-6 text-center text-on-surface-variant">No findings found.</td></tr>'}</tbody></table></div></div>`;
    panel.querySelectorAll('[data-live-finding]').forEach(button => button.addEventListener('click', () => {
      if (typeof openFindingDetail === 'function') openFindingDetail(button.getAttribute('data-live-finding'));
    }));
  }

  function renderGraph(graph) {
    const panel = ensurePanel('section-knowledge-graph', 'trace-live-graph-panel');
    if (!panel || !graph) return;
    const neo4j = graph.neo4j || { status: 'not_configured', connected: false };
    const isConnected = neo4j.connected === true;
    const connectionLabel = isConnected
      ? 'Neo4j database connected'
      : neo4j.status === 'not_configured'
        ? 'Neo4j not configured'
        : neo4j.status === 'error'
          ? 'Neo4j graph error'
          : 'Neo4j database disconnected';
    const connectionClasses = isConnected
      ? 'bg-primary-container/40 text-primary border-primary/20'
      : 'bg-error-container/60 text-error border-error/20';
    const connectionDot = isConnected ? 'bg-primary' : 'bg-error';
    const connectionMessage = !isConnected && neo4j.message
      ? `<p class="font-body-sm text-body-sm text-error">${escapeHtml(neo4j.message)} Showing the local workspace graph instead.</p>`
      : '';
    panel.innerHTML = `<div class="flex flex-col gap-3"><div class="flex flex-wrap items-center justify-between gap-3"><div><div class="font-code-sm text-code-sm uppercase tracking-wider text-primary">Live relationship map</div><h2 class="font-title-lg text-title-lg text-on-surface font-semibold mt-1">Connected workspace graph</h2></div><div class="flex flex-wrap items-center gap-3"><span class="font-code-sm text-code-sm text-on-surface-variant">${graph.nodes?.length || 0} nodes · ${graph.edges?.length || 0} relationships</span><span role="status" aria-label="${escapeHtml(connectionLabel)}" title="${escapeHtml(neo4j.message || connectionLabel)}" class="inline-flex items-center gap-2 rounded-full border px-3 py-1.5 font-code-sm text-code-sm ${connectionClasses}"><span class="h-2 w-2 rounded-full ${connectionDot}"></span>${escapeHtml(connectionLabel)}</span></div></div>${connectionMessage}<div class="flex flex-wrap gap-2">${(graph.nodes || []).slice(0, 12).map(node => `<span class="rounded-full bg-surface-container-low px-3 py-1 font-code-sm text-code-sm text-on-surface-variant">${escapeHtml(node.type)} · ${escapeHtml(node.label)}</span>`).join('')}</div></div>`;
  }

  function renderCopilotResponse(message, response, container) {
    const aiMsg = document.createElement('div');
    aiMsg.className = 'flex items-end gap-3 self-start';
    aiMsg.innerHTML = `<div class="w-8 h-8 rounded-full bg-secondary-container text-primary flex items-center justify-center shrink-0"><span class="material-symbols-outlined text-[16px]">auto_awesome</span></div><div class="max-w-[80%] flex flex-col gap-2"><div class="bg-surface-container-lowest rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm border border-outline-variant/30"><p class="font-body-md text-body-md text-on-surface mb-2">${escapeHtml(response.response || 'TRACE returned no response.')}</p><div class="flex items-center gap-4 mt-3 pt-3 border-t border-outline-variant/20 font-code-sm text-code-sm"><span>Confidence: <strong class="text-primary">${escapeHtml(Math.round((response.conflict_confidence || 0) * (response.conflict_confidence > 1 ? 1 : 100)))}%</strong></span><span>Provider: <strong class="text-primary">${escapeHtml(response.provider || 'TRACE')}</strong></span></div>${response.citations?.length ? `<div class="mt-3 font-code-sm text-code-sm text-on-surface-variant">${response.citations.length} verified citation(s)</div>` : ''}</div></div>`;
    container.appendChild(aiMsg);
    container.scrollTop = container.scrollHeight;
  }

  window.traceCopilotResponse = async function (message, container) {
    const aiMsg = document.createElement('div');
    aiMsg.className = 'flex items-end gap-3 self-start';
    aiMsg.innerHTML = `<div class="w-8 h-8 rounded-full bg-secondary-container text-primary flex items-center justify-center shrink-0"><span class="material-symbols-outlined text-[16px]">auto_awesome</span></div><div class="max-w-[80%] flex flex-col gap-2"><div class="bg-surface-container-lowest rounded-2xl rounded-tl-sm px-4 py-3 shadow-sm border border-outline-variant/30"><div class="copilot-content font-body-md text-body-md text-on-surface mb-2 whitespace-pre-wrap"><span class="italic text-on-surface-variant">Analyzing workspace policies &amp; evidence…</span></div><div class="copilot-footer hidden flex items-center gap-4 mt-3 pt-3 border-t border-outline-variant/20 font-code-sm text-code-sm"><span>Confidence: <strong class="text-primary copilot-conf">95%</strong></span><span>Provider: <strong class="text-primary copilot-prov">trace-llama3.1-v3</strong></span></div><div class="copilot-citations hidden mt-3 font-code-sm text-code-sm text-on-surface-variant"></div></div></div>`;
    container.appendChild(aiMsg);
    container.scrollTop = container.scrollHeight;

    const contentEl = aiMsg.querySelector('.copilot-content');
    const footerEl = aiMsg.querySelector('.copilot-footer');
    const confEl = aiMsg.querySelector('.copilot-conf');
    const provEl = aiMsg.querySelector('.copilot-prov');
    const citationsEl = aiMsg.querySelector('.copilot-citations');

    try {
      let token = null;
      try {
        token = window.parent !== window && window.parent.TRACE_getAuthToken
          ? await window.parent.TRACE_getAuthToken()
          : window.localStorage.getItem('trace_token');
      } catch (_) {}

      const headers = { 'Content-Type': 'application/json' };
      if (token) headers.Authorization = `Bearer ${token}`;

      const res = await fetch(`${API_BASE}/copilot/stream`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ message }),
      });

      if (!res.ok) {
        const fallbackRes = await request('/copilot/message', { method: 'POST', body: JSON.stringify({ message }) });
        aiMsg.remove();
        renderCopilotResponse(message, fallbackRes, container);
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = '';
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const jsonStr = line.slice(6).trim();
          if (!jsonStr || jsonStr === '[DONE]') continue;
          try {
            const ev = JSON.parse(jsonStr);
            if (ev.type === 'token') {
              accumulated += ev.content;
              contentEl.textContent = accumulated;
              container.scrollTop = container.scrollHeight;
            } else if (ev.type === 'metadata') {
              footerEl.classList.remove('hidden');
              if (ev.conflict_confidence != null) confEl.textContent = `${ev.conflict_confidence}%`;
              if (ev.provider) provEl.textContent = ev.provider;
            } else if (ev.type === 'citations' && ev.citations && ev.citations.length) {
              citationsEl.classList.remove('hidden');
              citationsEl.textContent = `${ev.citations.length} verified citation(s)`;
            } else if (ev.type === 'status') {
              if (!accumulated) contentEl.innerHTML = `<span class="italic text-on-surface-variant">${escapeHtml(ev.message)}</span>`;
            }
          } catch (_) {}
        }
      }

      if (!accumulated.trim()) {
        contentEl.textContent = 'TRACE returned an empty response.';
      }
      footerEl.classList.remove('hidden');
    } catch (error) {
      aiMsg.remove();
      renderCopilotResponse(message, { response: `TRACE could not reach the copilot service: ${error.message}`, provider: 'Offline' }, container);
    }
  };

  window.traceUploadFiles = async function (files) {
    const selected = Array.from(files || []);
    if (!selected.length) return;
    const badge = document.getElementById('sync-badge');
    if (badge) { badge.classList.remove('hidden'); badge.innerText = 'Uploading...'; }
    try {
      for (const file of selected) {
        if (window.parent !== window && window.parent.TRACE_uploadDocument) {
          await window.parent.TRACE_uploadDocument(file);
        } else {
          const form = new FormData();
          form.append('file', file);
          await request('/documents/upload', { method: 'POST', body: form });
        }
      }
      if (badge) badge.innerText = 'Uploaded';
      await loadLiveData();
    } catch (error) {
      if (badge) badge.innerText = 'Upload failed';
      const panel = ensurePanel('section-documents', 'trace-live-documents-panel');
      if (panel) panel.insertAdjacentHTML('afterbegin', `<div class="mb-3 rounded-lg bg-error-container px-3 py-2 font-body-sm text-body-sm text-error">${escapeHtml(error.message)}</div>`);
    }
  };

  function updateCopilotStatus(statusData) {
    const dot = document.getElementById('copilot-status-dot');
    const nameEl = document.getElementById('copilot-model-name');
    const tagEl = document.getElementById('copilot-engine-tag');
    if (!dot || !nameEl || !tagEl) return;
    const provider = (statusData?.provider || '').toLowerCase();
    const isNvidia = provider.includes('nvidia');
    const isOpenAI = provider.includes('openai') || provider.includes('groq');
    const defaultModel = isNvidia ? 'llama-3.1-8b-instruct' : (isOpenAI ? 'llama-3.1-8b-instant' : 'llama3.1');
    if (statusData && statusData.status === 'online') {
      dot.className = 'w-2 h-2 rounded-full bg-emerald-500 animate-pulse';
      nameEl.textContent = statusData.model || defaultModel;
      tagEl.className = 'text-[10px] px-1.5 py-0.5 rounded bg-secondary-container text-primary font-medium';
      tagEl.textContent = isNvidia ? 'NVIDIA NIM Online' : (isOpenAI ? 'Cloud LLM Online' : 'Ollama Online');
    } else {
      dot.className = 'w-2 h-2 rounded-full bg-rose-500';
      nameEl.textContent = statusData?.model || (statusData?.status === 'not_configured' ? 'Not Configured' : 'Offline');
      tagEl.className = 'text-[10px] px-1.5 py-0.5 rounded bg-rose-100 text-rose-800 font-medium';
      tagEl.textContent = statusData?.provider ? `${statusData.provider} Offline` : 'Backend Offline';
    }
  }

  async function loadLiveData() {
    const results = await Promise.allSettled([
      request('/dashboard/overview'),
      request('/documents?skip=0&limit=50'),
      request('/findings?skip=0&limit=50'),
      request('/graph'),
      request('/copilot/status'),
    ]);
    const [overview, documents, findings, graph, copilotStatus] = results;
    if (overview.status === 'fulfilled') renderDashboard(overview.value);
    if (documents.status === 'fulfilled') renderDocuments(documents.value.items || []);
    if (findings.status === 'fulfilled') renderFindings(findings.value.items || []);
    if (graph.status === 'fulfilled') {
      renderGraph(graph.value);
    } else {
      console.error('Failed to load TRACE knowledge graph status', graph.reason);
      renderGraph({
        nodes: [],
        edges: [],
        neo4j: {
          status: 'error',
          connected: false,
          message: 'Could not check Neo4j or load the knowledge graph. Check that the backend is running.',
        },
      });
    }
    if (copilotStatus.status === 'fulfilled') {
      updateCopilotStatus(copilotStatus.value);
    } else {
      updateCopilotStatus({ status: 'offline' });
    }
  }

  window.traceLogin = async function (email, password) {
    try {
      const body = new URLSearchParams({ username: email, password });
      const response = await request('/auth/login', { method: 'POST', body });
      if (response && response.access_token) {
        window.localStorage.setItem('trace_token', response.access_token);
        let userData = null;
        try {
          userData = await request('/auth/me', {
            headers: { 'Authorization': `Bearer ${response.access_token}` }
          });
        } catch (_) { }
        if (!userData) throw new Error('The TRACE API could not verify this account.');
        window.localStorage.setItem('trace_current_user', JSON.stringify(userData));
        return { success: true, user: userData };
      }
    } catch (error) {
      let msg = 'Incorrect email or password.';
      try {
        const parsed = JSON.parse(error.message);
        if (parsed.detail) msg = parsed.detail;
      } catch (_) { }
      throw new Error(msg);
    }
    throw new Error('Incorrect email or password.');
  };

  window.traceRegister = async function (fullName, email, role, password) {
    const response = await request('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ email, password, full_name: fullName, role }),
    });
    if (!response) throw new Error('TRACE registration failed.');
    return await window.traceLogin(email, password);
  };

  window.loadLiveData = loadLiveData;
  window.setTimeout(loadLiveData, 250);
  window.setInterval(loadLiveData, 15000);
})();

// ============================================================================
// TRACE ENHANCED CONTROLLERS: Knowledge Graph, Tabs, Export & Document Library
// ============================================================================

// 1. Universal Toast Notification
function showTraceToast(title, desc, icon = 'check_circle', duration = 3800) {
  let container = document.getElementById('trace-toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'trace-toast-container';
    container.className = 'fixed bottom-5 right-5 z-[9999] flex flex-col gap-2.5 max-w-sm pointer-events-none';
    document.body.appendChild(container);
  }

  const toast = document.createElement('div');
  toast.className = 'pointer-events-auto flex items-start gap-3 p-3.5 rounded-xl bg-surface-container-lowest border border-outline-variant/60 shadow-[0_8px_30px_rgba(18,55,42,0.15)] text-on-surface transform translate-y-3 opacity-0 transition-all duration-300';
  toast.innerHTML = `
    <div class="w-8 h-8 rounded-lg bg-primary/10 text-primary flex items-center justify-center shrink-0 mt-0.5">
      <span class="material-symbols-outlined text-[18px]">${escapeHtml(icon)}</span>
    </div>
    <div class="flex-1 pr-1">
      <div class="font-title-sm text-xs font-bold text-on-surface leading-tight">${escapeHtml(title)}</div>
      <div class="font-body-sm text-[11px] text-on-surface-variant leading-relaxed mt-0.5">${escapeHtml(desc)}</div>
    </div>
    <button class="text-outline hover:text-on-surface p-0.5 rounded transition-colors" onclick="this.parentElement.remove()">
      <span class="material-symbols-outlined text-[15px]">close</span>
    </button>
  `;

  container.appendChild(toast);
  requestAnimationFrame(() => {
    toast.classList.remove('translate-y-3', 'opacity-0');
    toast.classList.add('translate-y-0', 'opacity-100');
  });

  setTimeout(() => {
    toast.classList.add('opacity-0', 'translate-y-2');
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// 2. Trigger Browser File Download
function triggerDownload(filename, content, mimeType = 'text/plain') {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// Helper to escape HTML safely
function escapeHtml(str) {
  if (str == null) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ============================================================================
// KNOWLEDGE GRAPH INTERACTIVE ENGINE
// ============================================================================
document.addEventListener('DOMContentLoaded', () => {
  const KNOWLEDGE_GRAPH_ENTITIES = {
    'OBL-882': {
      id: 'OBL-882',
      type: 'obligations',
      category: 'Obligation',
      title: 'Security Incident Reporting',
      icon: 'warning',
      iconBg: '#EF4444',
      riskScore: 88,
      riskLabel: 'Critical Risk',
      riskBadgeClass: 'border-[#EF4444]/30 bg-[#FEF2F2] text-[#EF4444]',
      desc: 'Notification requirement triggered immediately upon detection or confirmation of an unauthorized network breach or client credential exposure.',
      hasConflict: true,
      conflictLeftTitle: 'Customer Contract',
      conflictLeftTime: '4 hours',
      conflictLeftCode: 'OBL-882',
      conflictRightTitle: 'Security Policy',
      conflictRightTime: '24 hours',
      conflictRightCode: 'POL-221',
      slaDiff: '20 hours delay risk',
      impact: 'High risk of non-compliance, statutory CERT-In penalty under IT Directions 2022, and contractual liquidated damages under Section 11.4 of Customer A agreement.',
      relCount: 6,
      docCount: 2,
      relationships: [
        { id: 'CON-447', title: 'Customer A Master Agreement', type: 'Contract', icon: 'description', color: '#176B4D', label: 'CONTAINS', badgeBg: '#ECFDF5', badgeText: '#065F46' },
        { id: 'POL-221', title: 'Enterprise Security Policy', type: 'Policy', icon: 'shield', color: '#1D4ED8', label: 'CONFLICTS WITH', badgeBg: '#FEF2F2', badgeText: '#DC2626', conflict: true },
        { id: 'REG-118', title: 'CERT-In / IODP Directives', type: 'Regulation', icon: 'assured_workload', color: '#2563EB', label: 'GOVERNS', badgeBg: '#F5F3FF', badgeText: '#6D28D9' },
        { id: 'DEAD-276', title: '4h Incident Window', type: 'Deadline', icon: 'schedule', color: '#0D9488', label: 'REQUIRES', badgeBg: '#ECFDF5', badgeText: '#065F46' },
        { id: 'SYS-013', title: 'SIEM / Pager Telemetry', type: 'System', icon: 'dns', color: '#334155', label: 'TRIGGERS', badgeBg: '#F3F4F6', badgeText: '#4B5563' },
        { id: 'TEAM-034', title: 'Security Operations (SecOps)', type: 'Team', icon: 'groups', color: '#7C3AED', label: 'ASSIGNED TO', badgeBg: '#FFF7ED', badgeText: '#C2410C' }
      ],
      documents: [
        { title: 'Global Alpha MSA.pdf', ref: 'CON-447 · Page 14, §11.4', quote: '“Vendor must formally report any confirmed or suspected security incident to Customer Security Lead within 4 hours of detection.”', hash: '7f83b165...verified' },
        { title: 'IT Security Baseline v2.4.docx', ref: 'POL-221 · Page 32, §4.1.2', quote: '“External breach notification to third parties shall only proceed following internal forensics completion, capped at 24 hours.”', hash: '4e91c780...verified' }
      ],
      cypher: "MATCH (c:Contract)-[:CONTAINS]->(o:Obligation)\nMATCH (o)-[r:CONFLICTS_WITH]->(p:Policy)\nWHERE o.id = 'OBL-882'\nRETURN c, o, r, p;"
    },
    'CON-447': {
      id: 'CON-447',
      type: 'contracts',
      category: 'Contract',
      title: 'Customer A Master Agreement',
      icon: 'description',
      iconBg: '#176B4D',
      riskScore: 24,
      riskLabel: 'Low Risk',
      riskBadgeClass: 'border-[#176B4D]/30 bg-[#F0FDF4] text-[#176B4D]',
      desc: 'Master Services Agreement governing enterprise deployment, SLA tiers, and strict security compliance stipulations with Customer A.',
      hasConflict: false,
      impact: 'Direct customer covenants require rapid incident response and audit compliance. Downstream liability capped at 2x annual contract value.',
      relCount: 2,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'CONTAINS', badgeBg: '#ECFDF5', badgeText: '#065F46' },
        { id: 'CUS-102', title: 'Customer CUS-102', type: 'Customer', icon: 'person', color: '#0284C7', label: 'SIGNATORY', badgeBg: '#F3F4F6', badgeText: '#4B5563' }
      ],
      documents: [
        { title: 'Customer A Master Agreement.pdf', ref: 'CON-447 · Clause 11.4', quote: '“Vendor covenants to maintain SOC2 Type II compliance and deliver breach dispatches within agreed 4-hour SLA windows.”', hash: '8a12d90e...verified' }
      ],
      cypher: "MATCH (c:Contract {id: 'CON-447'})-[:CONTAINS]->(o:Obligation)\nRETURN c, o;"
    },
    'CUS-102': {
      id: 'CUS-102',
      type: 'contracts',
      category: 'Customer',
      title: 'Customer CUS-102',
      icon: 'person',
      iconBg: '#0284C7',
      riskScore: 12,
      riskLabel: 'Enterprise Account',
      riskBadgeClass: 'border-[#0284C7]/30 bg-[#EAF3FA] text-[#0284C7]',
      desc: 'Primary enterprise client for MSA CON-447 with dedicated tier-1 support and strict breach reporting covenants.',
      hasConflict: false,
      impact: 'High strategic value client. Escalations require direct communication with VP Legal and VP Compliance.',
      relCount: 1,
      docCount: 1,
      relationships: [
        { id: 'CON-447', title: 'Customer A Master Agreement', type: 'Contract', icon: 'description', color: '#176B4D', label: 'PARTY TO', badgeBg: '#ECFDF5', badgeText: '#065F46' }
      ],
      documents: [
        { title: 'Global Alpha MSA.pdf', ref: 'Preamble', quote: '“Parties: Customer CUS-102 Inc. and Vendor TRACE Enterprise Systems.”', hash: '7f83b165...verified' }
      ],
      cypher: "MATCH (c:Customer {id: 'CUS-102'})<-[:SIGNATORY]-(con:Contract)\nRETURN c, con;"
    },
    'REG-118': {
      id: 'REG-118',
      type: 'regulations',
      category: 'Regulation',
      title: 'CERT-In / IODP Directives',
      icon: 'assured_workload',
      iconBg: '#2563EB',
      riskScore: 82,
      riskLabel: 'Statutory Mandate',
      riskBadgeClass: 'border-[#2563EB]/30 bg-[#EFF6FF] text-[#2563EB]',
      desc: 'Indian Computer Emergency Response Team (CERT-In) Cyber Security Directions 2022 and DPDP Act 2023 statutory obligations.',
      hasConflict: false,
      impact: 'Statutory compliance is legally binding. Failure to report cyber incidents within 6 hours can result in penal liabilities under Section 70B(7) of the IT Act.',
      relCount: 2,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'GOVERNS', badgeBg: '#F5F3FF', badgeText: '#6D28D9' },
        { id: 'SYS-013', title: 'SIEM / Pager Telemetry', type: 'System', icon: 'dns', color: '#334155', label: 'MANDATES LOGGING', badgeBg: '#F3F4F6', badgeText: '#4B5563' }
      ],
      documents: [
        { title: 'CERT-In Cyber Security Directions 2022.pdf', ref: 'REG-118 · Direction 5.1(b)', quote: '“Any cyber incident specified in Annexure I must be reported within 6 hours of noticing to CERT-In.”', hash: '3c82ef91...verified' }
      ],
      cypher: "MATCH (r:Regulation {id: 'REG-118'})-[:GOVERNS]->(o:Obligation)\nRETURN r, o;"
    },
    'DEAD-276': {
      id: 'DEAD-276',
      type: 'deadlines',
      category: 'Deadline',
      title: '4h Incident Window',
      icon: 'schedule',
      iconBg: '#0D9488',
      riskScore: 70,
      riskLabel: 'Tight Deadline',
      riskBadgeClass: 'border-[#0D9488]/30 bg-[#ECFDF5] text-[#0D9488]',
      desc: 'Strict 4-hour countdown timer triggered upon initial anomalous activity detection or SIEM alert confirmation.',
      hasConflict: false,
      impact: 'Leaves minimal buffer (4 hours) between triage and external notification. Requires automated dispatch playbooks.',
      relCount: 1,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'BOUND BY', badgeBg: '#ECFDF5', badgeText: '#065F46' }
      ],
      documents: [
        { title: 'Global Alpha MSA.pdf', ref: 'DEAD-276 · Schedule B', quote: '“Incident notification clock initiates upon automated telemetry alert timestamp.”', hash: '7f83b165...verified' }
      ],
      cypher: "MATCH (d:Deadline {id: 'DEAD-276'})<-[:REQUIRES]-(o:Obligation)\nRETURN d, o;"
    },
    'SYS-013': {
      id: 'SYS-013',
      type: 'teams',
      category: 'System',
      title: 'SIEM / Pager Telemetry',
      icon: 'dns',
      iconBg: '#334155',
      riskScore: 18,
      riskLabel: 'Operational',
      riskBadgeClass: 'border-[#334155]/30 bg-[#F1F5F9] text-[#334155]',
      desc: 'Cloud SIEM integration with automated PagerDuty on-call webhook dispatch and audit trail logging.',
      hasConflict: false,
      impact: 'Primary technical control for capturing breach timestamps and dispatching alerts to on-call engineers.',
      relCount: 1,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'TRIGGERS', badgeBg: '#F3F4F6', badgeText: '#4B5563' }
      ],
      documents: [
        { title: 'SecOps Telemetry Integration Guide.pdf', ref: 'SYS-013 · Config Spec', quote: '“Automated webhooks emit structured JSON payload to PagerDuty rotation within 90 seconds.”', hash: '5b112d8a...verified' }
      ],
      cypher: "MATCH (s:System {id: 'SYS-013'})<-[:TRIGGERS]-(o:Obligation)\nRETURN s, o;"
    },
    'TEAM-034': {
      id: 'TEAM-034',
      type: 'teams',
      category: 'Team',
      title: 'Security Operations (SecOps)',
      icon: 'groups',
      iconBg: '#7C3AED',
      riskScore: 15,
      riskLabel: 'Active Rotation',
      riskBadgeClass: 'border-[#7C3AED]/30 bg-[#F5F3FF] text-[#7C3AED]',
      desc: '24/7 Security Operations Center tier-1 triage and incident response incident commanders.',
      hasConflict: false,
      impact: 'Directly accountable for investigating anomalies and escalating to Legal Counsel and compliance officers.',
      relCount: 1,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'ASSIGNED TO', badgeBg: '#FFF7ED', badgeText: '#C2410C' }
      ],
      documents: [
        { title: 'SecOps Runbook v3.1.docx', ref: 'TEAM-034 · Chapter 2', quote: '“Incident commander must notify CISO and Legal Lead for any potential breach category.”', hash: '9f24ac78...verified' }
      ],
      cypher: "MATCH (t:Team {id: 'TEAM-034'})<-[:ASSIGNED_TO]-(o:Obligation)\nRETURN t, o;"
    },
    'DOC-907': {
      id: 'DOC-907',
      type: 'policies',
      category: 'Policy Document',
      title: 'Incident Response Plan',
      icon: 'description',
      iconBg: '#0284C7',
      riskScore: 35,
      riskLabel: 'Needs Review',
      riskBadgeClass: 'border-[#0284C7]/30 bg-[#EAF3FA] text-[#0284C7]',
      desc: 'Formal runbook guiding IT and SecOps during active security containment and stakeholder communications.',
      hasConflict: false,
      impact: 'Requires playbook update to incorporate automated CERT-In dispatch templates and pre-approved dispatches.',
      relCount: 1,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'REFERENCES', badgeBg: '#F3F4F6', badgeText: '#4B5563' }
      ],
      documents: [
        { title: 'Incident Response Plan.pdf', ref: 'DOC-907 · Annexure C', quote: '“Pre-approved escalation matrix for client covenants and statutory bodies.”', hash: '1a77bf32...verified' }
      ],
      cypher: "MATCH (d:Document {id: 'DOC-907'})<-[:REFERENCES]-(o:Obligation)\nRETURN d, o;"
    },
    'POL-221': {
      id: 'POL-221',
      type: 'policies',
      category: 'Policy',
      title: 'Enterprise Security Policy',
      icon: 'shield',
      iconBg: '#1D4ED8',
      riskScore: 76,
      riskLabel: 'High Risk',
      riskBadgeClass: 'border-[#EA580C]/30 bg-[#FFF7ED] text-[#EA580C]',
      desc: 'Internal corporate security guideline specifying incident response phases, communications embargo, and forensics requirements.',
      hasConflict: true,
      conflictLeftTitle: 'Internal Policy',
      conflictLeftTime: '24 hours',
      conflictLeftCode: 'POL-221',
      conflictRightTitle: 'Contractual Obligation',
      conflictRightTime: '4 hours',
      conflictRightCode: 'OBL-882',
      slaDiff: 'Policy needs amendment to align with 4h contract SLA',
      impact: 'Engineering and SecOps teams adhering to this internal 24-hour policy would inadvertently violate Customer A contract covenants.',
      relCount: 2,
      docCount: 1,
      relationships: [
        { id: 'OBL-882', title: 'Security Incident Reporting', type: 'Obligation', icon: 'warning', color: '#EF4444', label: 'CONFLICTS WITH', badgeBg: '#FEF2F2', badgeText: '#DC2626', conflict: true },
        { id: 'DOC-907', title: 'Incident Response Plan', type: 'Policy', icon: 'description', color: '#0284C7', label: 'IMPLEMENTS', badgeBg: '#F3F4F6', badgeText: '#4B5563' }
      ],
      documents: [
        { title: 'Enterprise IT Security Baseline v2.4.docx', ref: 'POL-221 · §4.1.2', quote: '“Forensic validation period must conclude within 24 hours before incident communications are dispatched.”', hash: '4e91c780...verified' }
      ],
      cypher: "MATCH (p:Policy {id: 'POL-221'})<-[:CONFLICTS_WITH]-(o:Obligation)\nRETURN p, o;"
    }
  };

  let activeEntityId = 'OBL-882';
  let currentZoom = 1;
  let physicsActive = false;

  // 1. SELECT NODE & POPULATE DETAIL PANEL
  function selectKnowledgeGraphNode(nodeId) {
    const data = KNOWLEDGE_GRAPH_ENTITIES[nodeId];
    if (!data) return;
    activeEntityId = nodeId;

    // Highlight node on canvas
    document.querySelectorAll('.kg-node').forEach(node => {
      if (node.getAttribute('data-kg-id') === nodeId) {
        node.classList.add('ring-4', 'ring-primary', 'shadow-lg', 'scale-105');
      } else {
        node.classList.remove('ring-4', 'ring-primary', 'shadow-lg', 'scale-105');
      }
    });

    // Update Header
    const iconEl = document.getElementById('kg-panel-icon');
    const titleEl = document.getElementById('kg-panel-title');
    const codeEl = document.getElementById('kg-panel-code');
    const scoreBadge = document.getElementById('kg-panel-score-badge');
    const scoreLabel = document.getElementById('kg-panel-score-label');
    const scoreVal = document.getElementById('kg-panel-score-val');

    if (iconEl) {
      iconEl.style.backgroundColor = data.iconBg;
      iconEl.innerHTML = `<span class="material-symbols-outlined text-[20px]">${data.icon}</span>`;
    }
    if (titleEl) titleEl.innerText = data.title;
    if (codeEl) codeEl.innerText = `${data.id} • ${data.category}`;

    if (scoreBadge && scoreLabel && scoreVal) {
      scoreBadge.className = `self-end mt-[-30px] flex flex-col items-center border rounded-full px-3 py-1 ${data.riskBadgeClass}`;
      scoreLabel.innerHTML = `<span class="material-symbols-outlined text-[14px]">${data.riskScore > 70 ? 'warning' : 'verified'}</span> ${data.riskLabel}`;
      scoreVal.innerText = `${data.riskScore} / 100`;
    }

    // Update Tab Counters
    const relCountEl = document.getElementById('kg-rel-count');
    const docCountEl = document.getElementById('kg-doc-count');
    if (relCountEl) relCountEl.innerText = data.relCount;
    if (docCountEl) docCountEl.innerText = data.docCount;

    // Tab 1: Overview
    const descEl = document.getElementById('kg-panel-desc');
    const impactEl = document.getElementById('kg-panel-impact');
    const conflictCard = document.getElementById('kg-panel-conflict-card');
    if (descEl) descEl.innerText = data.desc;
    if (impactEl) impactEl.innerText = data.impact;

    if (conflictCard) {
      if (data.hasConflict) {
        conflictCard.style.display = 'block';
        conflictCard.innerHTML = `
          <div class="p-3 border-b border-[#EF4444]/20 flex items-center gap-1.5 bg-[#FEF2F2]">
            <span class="material-symbols-outlined text-[#EF4444] text-[16px]">warning</span>
            <span class="font-title-sm text-sm font-semibold text-[#EF4444]">Conflict Detected</span>
          </div>
          <div class="p-3 flex items-center justify-between gap-2">
            <div class="flex-1 border border-[#176B4D]/30 bg-[#F0FDF4] rounded-lg p-2 flex flex-col items-center text-center">
              <span class="flex items-center gap-1 font-title-sm text-[10px] text-[#176B4D] font-bold uppercase">${data.conflictLeftTitle}</span>
              <span class="font-title-lg text-lg text-[#176B4D] font-bold mt-1">${data.conflictLeftTime}</span>
              <span class="font-code-sm text-[9px] text-[#176B4D]/70 uppercase">(${data.conflictLeftCode})</span>
            </div>
            <span class="font-title-lg text-lg font-bold text-[#6B7280]">VS</span>
            <div class="flex-1 border border-[#EF4444]/30 bg-[#FEF2F2] rounded-lg p-2 flex flex-col items-center text-center">
              <span class="flex items-center gap-1 font-title-sm text-[10px] text-[#EF4444] font-bold uppercase">${data.conflictRightTitle}</span>
              <span class="font-title-lg text-lg text-[#EF4444] font-bold mt-1">${data.conflictRightTime}</span>
              <span class="font-code-sm text-[9px] text-[#EF4444]/70 uppercase">(${data.conflictRightCode})</span>
            </div>
          </div>
          <div class="px-4 py-2 bg-[#FEE2E2] flex justify-between items-center text-[#B91C1C] font-semibold text-xs border-t border-[#FCA5A5]">
            <span>Discrepancy:</span>
            <span>${data.slaDiff}</span>
          </div>
        `;
      } else {
        conflictCard.style.display = 'none';
      }
    }

    // Tab 2: Relationships list
    const relList = document.getElementById('kg-relationships-list');
    if (relList) {
      relList.innerHTML = data.relationships.map(rel => `
        <div data-target-node="${rel.id}" class="kg-rel-item flex items-center justify-between p-2.5 rounded-lg ${rel.conflict ? 'bg-[#FEF2F2] border border-[#FECACA] hover:border-error' : 'bg-surface-container-low border border-outline-variant/30 hover:border-primary/50'} cursor-pointer transition-colors">
          <div class="flex items-center gap-2.5">
            <div class="w-7 h-7 rounded-full text-white flex items-center justify-center shrink-0 text-xs font-bold" style="background-color: ${rel.color};">
              <span class="material-symbols-outlined text-[16px]">${rel.icon}</span>
            </div>
            <div>
              <div class="font-title-sm text-xs font-bold text-on-surface">${escapeHtml(rel.title)}</div>
              <div class="font-code-sm text-[10px] ${rel.conflict ? 'text-[#DC2626] font-semibold' : 'text-outline'}">${rel.id} • ${rel.type}</div>
            </div>
          </div>
          <span class="px-2 py-0.5 rounded text-[10px] font-bold flex items-center gap-1" style="background-color: ${rel.badgeBg}; color: ${rel.badgeText};">
            ${rel.conflict ? '<span class="material-symbols-outlined text-[12px]">warning</span>' : ''} ${rel.label}
          </span>
        </div>
      `).join('');

      relList.querySelectorAll('.kg-rel-item').forEach(item => {
        item.addEventListener('click', () => {
          const target = item.getAttribute('data-target-node');
          if (target) selectKnowledgeGraphNode(target);
        });
      });
    }

    // Tab 3: Documents list
    const docPanel = document.getElementById('kg-tab-panel-documents');
    if (docPanel) {
      docPanel.innerHTML = `
        <div class="flex items-center justify-between text-xs text-outline font-code-sm">
          <span>PROVENANCE EVIDENCE</span>
          <span>${data.documents.length} SOURCE DOCUMENT(S)</span>
        </div>
        ${data.documents.map(doc => `
          <div class="p-3 rounded-lg bg-surface-container-low border border-outline-variant/40 flex flex-col gap-2">
            <div class="flex items-center justify-between">
              <span class="font-title-sm text-xs font-bold text-[#176B4D] flex items-center gap-1">
                <span class="material-symbols-outlined text-[15px]">description</span> ${escapeHtml(doc.title)}
              </span>
              <span class="px-2 py-0.5 rounded-full bg-secondary-container text-primary text-[10px] font-bold">${escapeHtml(doc.ref)}</span>
            </div>
            <p class="font-body-sm text-xs text-on-surface-variant italic border-l-2 border-primary/40 pl-2.5 py-0.5 bg-surface-container/40 rounded-r">
              ${escapeHtml(doc.quote)}
            </p>
            <div class="flex items-center justify-between pt-1 border-t border-outline-variant/20 text-[10px] font-code-sm text-outline">
              <span>SHA-256: ${escapeHtml(doc.hash)}</span>
              <button class="text-primary hover:underline font-bold" onclick="alert('Document Citation: ${escapeHtml(doc.title)}, Clause ${escapeHtml(doc.ref)} verified by deterministic engine.')">View Source</button>
            </div>
          </div>
        `).join('')}
      `;
    }

    // Tab 4: More (Cypher query code)
    const codeBlock = document.querySelector('#kg-tab-panel-more code');
    if (codeBlock) {
      codeBlock.innerText = data.cypher;
    }
  }

  // 2. ATTACH CLICK LISTENERS TO ALL GRAPH NODES
  document.querySelectorAll('.kg-node').forEach(node => {
    node.addEventListener('click', (e) => {
      e.stopPropagation();
      const id = node.getAttribute('data-kg-id');
      if (id) {
        selectKnowledgeGraphNode(id);
        showTraceToast(`Inspecting Entity: ${id}`, KNOWLEDGE_GRAPH_ENTITIES[id]?.title || id, 'hub');
      }
    });
  });

  // 3. TAB SWITCHER (Overview, Relationships, Documents, More)
  const tabButtons = document.querySelectorAll('.kg-tab-btn');
  const tabPanels = document.querySelectorAll('.kg-tab-panel');

  function switchKgTab(tabName) {
    tabButtons.forEach(btn => {
      if (btn.getAttribute('data-kg-tab') === tabName) {
        btn.classList.add('text-[#176B4D]', 'border-b-2', 'border-[#176B4D]', 'font-semibold');
        btn.classList.remove('text-outline', 'border-b-0', 'font-medium');
      } else {
        btn.classList.remove('text-[#176B4D]', 'border-b-2', 'border-[#176B4D]', 'font-semibold');
        btn.classList.add('text-outline', 'border-b-0', 'font-medium');
      }
    });

    tabPanels.forEach(panel => {
      if (panel.id === `kg-tab-panel-${tabName}`) {
        panel.classList.remove('hidden');
        panel.classList.add('flex');
      } else {
        panel.classList.add('hidden');
        panel.classList.remove('flex');
      }
    });
  }

  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.getAttribute('data-kg-tab');
      if (tab) switchKgTab(tab);
    });
  });

  // Overview "View Related Documents" button shortcut
  document.getElementById('kg-view-docs-btn')?.addEventListener('click', () => {
    switchKgTab('documents');
  });

  // Copy Node JSON button in More tab
  document.getElementById('kg-copy-json-btn')?.addEventListener('click', () => {
    const data = KNOWLEDGE_GRAPH_ENTITIES[activeEntityId];
    if (data) {
      navigator.clipboard.writeText(JSON.stringify(data, null, 2)).then(() => {
        showTraceToast('Copied to Clipboard', `Entity payload for ${data.id} copied as JSON.`, 'content_copy');
      });
    }
  });

  // Download Entity button in More tab
  document.getElementById('kg-download-entity-btn')?.addEventListener('click', () => {
    const data = KNOWLEDGE_GRAPH_ENTITIES[activeEntityId];
    if (data) {
      triggerDownload(`trace-node-${data.id.toLowerCase()}.json`, JSON.stringify(data, null, 2), 'application/json');
      showTraceToast('Entity Downloaded', `Saved ${data.id}.json`, 'download');
    }
  });

  // 4. GRAPH FILTER PILLS (All, Contracts, Policies, Regulations, Obligations, Deadlines, Teams)
  const filterPills = document.querySelectorAll('.kg-filter-btn');
  filterPills.forEach(pill => {
    pill.addEventListener('click', () => {
      const filter = pill.getAttribute('data-kg-filter');
      if (!filter) return;

      // Update styling
      filterPills.forEach(p => {
        p.classList.remove('bg-primary', 'text-on-primary', 'font-semibold', 'shadow-sm');
        p.classList.add('font-body-sm', 'text-body-sm', 'text-on-surface', 'hover:bg-surface-container');
      });
      pill.classList.add('bg-primary', 'text-on-primary', 'font-semibold', 'shadow-sm');
      pill.classList.remove('font-body-sm', 'text-body-sm', 'text-on-surface', 'hover:bg-surface-container');

      // Filter nodes
      const allNodes = document.querySelectorAll('.kg-node');
      let visibleCount = 0;
      allNodes.forEach(node => {
        const nodeType = node.getAttribute('data-kg-type');
        if (filter === 'all' || nodeType === filter) {
          node.style.opacity = '1';
          node.style.pointerEvents = 'auto';
          node.style.filter = 'none';
          visibleCount++;
        } else {
          node.style.opacity = '0.15';
          node.style.pointerEvents = 'none';
          node.style.filter = 'grayscale(100%)';
        }
      });

      showTraceToast('Knowledge Graph Filter Applied', `Showing ${filter.toUpperCase()} (${visibleCount} entities visible).`, 'filter_alt');
    });
  });

  // 5. GRAPH CONTROLS (Zoom in, Zoom out, Fit, Physics, Search)
  const graphCanvas = document.getElementById('knowledge-graph-svg');
  document.getElementById('btn-zoom-in')?.addEventListener('click', () => {
    if (currentZoom < 1.8) {
      currentZoom += 0.15;
      if (graphCanvas) graphCanvas.style.transform = `scale(${currentZoom})`;
    }
  });

  document.getElementById('btn-zoom-out')?.addEventListener('click', () => {
    if (currentZoom > 0.6) {
      currentZoom -= 0.15;
      if (graphCanvas) graphCanvas.style.transform = `scale(${currentZoom})`;
    }
  });

  document.getElementById('btn-fit')?.addEventListener('click', () => {
    currentZoom = 1;
    if (graphCanvas) graphCanvas.style.transform = 'scale(1)';
    showTraceToast('Graph Canvas Reset', 'Fit knowledge graph to 100% viewport.', 'fit_screen');
  });

  document.getElementById('btn-physics')?.addEventListener('click', (e) => {
    physicsActive = !physicsActive;
    const btn = e.currentTarget;
    if (physicsActive) {
      btn.classList.add('bg-primary', 'text-on-primary');
      btn.classList.remove('bg-secondary-container', 'text-primary');
      document.querySelectorAll('.kg-node').forEach(node => node.classList.add('animate-pulse'));
      showTraceToast('Force Simulation Active', 'Running live node attraction-repulsion physics simulation.', 'bubble_chart');
    } else {
      btn.classList.remove('bg-primary', 'text-on-primary');
      btn.classList.add('bg-secondary-container', 'text-primary');
      document.querySelectorAll('.kg-node').forEach(node => node.classList.remove('animate-pulse'));
      showTraceToast('Force Simulation Paused', 'Node physics anchored.', 'pause');
    }
  });

  // Search filter
  document.getElementById('kg-search-input')?.addEventListener('input', (e) => {
    const query = e.target.value.toLowerCase().trim();
    if (!query) {
      document.querySelectorAll('.kg-node').forEach(n => {
        n.style.opacity = '1';
        n.style.filter = 'none';
      });
      return;
    }
    document.querySelectorAll('.kg-node').forEach(node => {
      const id = node.getAttribute('data-kg-id') || '';
      const text = (node.textContent || '').toLowerCase();
      if (id.toLowerCase().includes(query) || text.includes(query)) {
        node.style.opacity = '1';
        node.style.filter = 'drop-shadow(0 0 8px rgba(23,107,77,0.8))';
      } else {
        node.style.opacity = '0.2';
        node.style.filter = 'grayscale(100%)';
      }
    });
  });

  // 6. EXPORT GRAPH MODAL HANDLERS
  const exportModal = document.getElementById('export-graph-modal');
  const openExportBtn = document.getElementById('export-graph-btn');
  const closeExportBtn = document.getElementById('close-export-modal-btn');
  const cancelExportBtn = document.getElementById('cancel-export-modal-btn');

  function openExportModal() {
    if (exportModal) {
      exportModal.classList.remove('hidden');
      exportModal.classList.add('flex');
    }
  }

  function closeExportModal() {
    if (exportModal) {
      exportModal.classList.add('hidden');
      exportModal.classList.remove('flex');
    }
  }

  if (openExportBtn) openExportBtn.addEventListener('click', openExportModal);
  if (closeExportBtn) closeExportBtn.addEventListener('click', closeExportModal);
  if (cancelExportBtn) cancelExportBtn.addEventListener('click', closeExportModal);

  // Close modal when clicking background
  if (exportModal) {
    exportModal.addEventListener('click', (e) => {
      if (e.target === exportModal) closeExportModal();
    });
  }

  // Export as JSON (Cytoscape / Neo4j Schema)
  document.getElementById('export-json-btn')?.addEventListener('click', () => {
    const graphData = {
      workspace: 'TRACE Enterprise Compliance Engine',
      exported_at: new Date().toISOString(),
      nodes: Object.values(KNOWLEDGE_GRAPH_ENTITIES).map(e => ({
        id: e.id,
        label: e.title,
        type: e.type,
        category: e.category,
        risk_score: e.riskScore,
        risk_label: e.riskLabel
      })),
      edges: [
        { id: 'edge-1', source: 'CON-447', target: 'OBL-882', label: 'CONTAINS' },
        { id: 'edge-2', source: 'CUS-102', target: 'CON-447', label: 'PARTY_TO' },
        { id: 'edge-3', source: 'REG-118', target: 'OBL-882', label: 'GOVERNS' },
        { id: 'edge-4', source: 'OBL-882', target: 'POL-221', label: 'CONFLICTS_WITH', mismatch: '4h vs 24h' },
        { id: 'edge-5', source: 'OBL-882', target: 'DEAD-276', label: 'REQUIRES' },
        { id: 'edge-6', source: 'SYS-013', target: 'OBL-882', label: 'TRIGGERS' },
        { id: 'edge-7', source: 'DOC-907', target: 'OBL-882', label: 'REFERENCES' },
        { id: 'edge-8', source: 'TEAM-034', target: 'OBL-882', label: 'ASSIGNED_TO' }
      ]
    };
    triggerDownload('trace_knowledge_graph.json', JSON.stringify(graphData, null, 2), 'application/json');
    closeExportModal();
    showTraceToast('Export Successful', 'Downloaded trace_knowledge_graph.json (9 nodes, 8 edges).', 'file_download');
  });

  // Export as SVG
  document.getElementById('export-svg-btn')?.addEventListener('click', () => {
    const svgEl = document.querySelector('#knowledge-graph-svg svg');
    if (svgEl) {
      const svgContent = `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600" width="800" height="600">\n${svgEl.innerHTML}\n</svg>`;
      triggerDownload('trace_knowledge_graph.svg', svgContent, 'image/svg+xml');
      closeExportModal();
      showTraceToast('Export Successful', 'Downloaded vector diagram trace_knowledge_graph.svg.', 'image');
    }
  });

  // Export as CSV Matrix
  document.getElementById('export-csv-btn')?.addEventListener('click', () => {
    const csvRows = [
      ['Node ID', 'Entity Name', 'Entity Type', 'Risk Score', 'Risk Level', 'Connected To', 'Relationship Type'],
      ['OBL-882', 'Security Incident Reporting', 'Obligation', '88', 'Critical', 'POL-221', 'CONFLICTS_WITH'],
      ['CON-447', 'Customer A Master Agreement', 'Contract', '24', 'Low', 'OBL-882', 'CONTAINS'],
      ['CUS-102', 'Customer CUS-102', 'Customer', '12', 'Low', 'CON-447', 'SIGNATORY'],
      ['REG-118', 'CERT-In / IODP Directives', 'Regulation', '82', 'Critical', 'OBL-882', 'GOVERNS'],
      ['DEAD-276', '4h Incident Window', 'Deadline', '70', 'High', 'OBL-882', 'REQUIRES'],
      ['SYS-013', 'SIEM / Pager Telemetry', 'System', '18', 'Low', 'OBL-882', 'TRIGGERS'],
      ['DOC-907', 'Incident Response Plan', 'Policy', '35', 'Medium', 'OBL-882', 'REFERENCES'],
      ['TEAM-034', 'Security Operations (SecOps)', 'Team', '15', 'Low', 'OBL-882', 'ASSIGNED_TO'],
      ['POL-221', 'Enterprise Security Policy', 'Policy', '76', 'High', 'OBL-882', 'CONFLICTS_WITH']
    ];
    const csvContent = csvRows.map(r => r.map(cell => `"${cell}"`).join(',')).join('\n');
    triggerDownload('trace_knowledge_graph_matrix.csv', csvContent, 'text/csv');
    closeExportModal();
    showTraceToast('Export Successful', 'Downloaded trace_knowledge_graph_matrix.csv.', 'table_chart');
  });

  // Export as Cypher CQL
  document.getElementById('export-cql-btn')?.addEventListener('click', () => {
    const cql = `// TRACE Enterprise Knowledge Graph Cypher Script
// Target: Neo4j Aura

CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;

MERGE (c:Contract {id: 'CON-447', name: 'Customer A Master Agreement', risk: 24})
MERGE (o:Obligation {id: 'OBL-882', name: 'Security Incident Reporting', risk: 88})
MERGE (p:Policy {id: 'POL-221', name: 'Enterprise Security Policy', risk: 76})
MERGE (r:Regulation {id: 'REG-118', name: 'CERT-In / IODP Directives', risk: 82})
MERGE (d:Deadline {id: 'DEAD-276', name: '4h Incident Window', window_hours: 4})
MERGE (s:System {id: 'SYS-013', name: 'SIEM / Pager Telemetry'})
MERGE (t:Team {id: 'TEAM-034', name: 'Security Operations'})
MERGE (doc:Document {id: 'DOC-907', name: 'Incident Response Plan'})

MERGE (c)-[:CONTAINS]->(o)
MERGE (r)-[:GOVERNS]->(o)
MERGE (o)-[:CONFLICTS_WITH {sla_mismatch: '4h vs 24h'}]->(p)
MERGE (o)-[:REQUIRES]->(d)
MERGE (s)-[:TRIGGERS]->(o)
MERGE (doc)-[:REFERENCES]->(o)
MERGE (t)-[:ASSIGNED_TO]->(o);
`;
    triggerDownload('trace_import_graph.cql', cql, 'text/plain');
    closeExportModal();
    showTraceToast('Export Successful', 'Downloaded Neo4j Cypher script trace_import_graph.cql.', 'terminal');
  });

  // 7. DOCUMENT LIBRARY: EXPORT & FILTERING
  document.getElementById('export-doc-list-btn')?.addEventListener('click', () => {
    const rows = [
      ['Document Name', 'Type', 'Upload Date', 'Team', 'Risk Score', 'Status'],
      ['Acme Corp MSA', 'Contract', '12 Sep 2026', 'Legal', '88', 'Active'],
      ['Data Retention Policy v2', 'Policy', '05 Sep 2026', 'Compliance', '42', 'Draft'],
      ['Vendor X NDA', 'Contract', '01 Aug 2024', 'Procurement', '71', 'Expired'],
      ['Global Alpha MSA', 'Contract', '15 Aug 2026', 'Legal', '88', 'Active'],
      ['Enterprise IT Security Baseline', 'Policy', '20 Aug 2026', 'SecOps', '76', 'Active'],
      ['CERT-In Cyber Security Directions', 'Regulation', '01 May 2022', 'Regulatory', '82', 'Active']
    ];
    const csvContent = rows.map(r => r.map(c => `"${c}"`).join(',')).join('\n');
    triggerDownload('trace_document_inventory.csv', csvContent, 'text/csv');
    showTraceToast('Document Inventory Exported', 'Downloaded trace_document_inventory.csv.', 'file_download');
  });

  // Document live filter by Type & Search
  const docTableBody = document.getElementById('documents-table-body');
  const docTypeFilter = document.getElementById('doc-type-filter');
  const docStatusFilter = document.getElementById('doc-status-filter');
  const docSearchInput = document.getElementById('doc-search-input');

  function filterDocumentsTable() {
    if (!docTableBody) return;
    const typeVal = (docTypeFilter?.value || 'all').toLowerCase();
    const statusVal = (docStatusFilter?.value || 'all').toLowerCase();
    const searchVal = (docSearchInput?.value || '').toLowerCase().trim();

    const trs = docTableBody.querySelectorAll('tr');
    trs.forEach(tr => {
      const text = tr.textContent.toLowerCase();
      const typeMatch = typeVal === 'all' || text.includes(typeVal);
      const statusMatch = statusVal === 'all' || text.includes(statusVal);
      const searchMatch = !searchVal || text.includes(searchVal);

      if (typeMatch && statusMatch && searchMatch) {
        tr.style.display = '';
      } else {
        tr.style.display = 'none';
      }
    });
  }

  if (docTypeFilter) docTypeFilter.addEventListener('change', filterDocumentsTable);
  if (docStatusFilter) docStatusFilter.addEventListener('change', filterDocumentsTable);
  if (docSearchInput) docSearchInput.addEventListener('input', filterDocumentsTable);

  // =========================================================================
  // 8. DEADLINES & OBLIGATIONS: REVIEW NOW & ADD OBLIGATION
  // =========================================================================

  // --- Elements & State ---
  const reviewOverdueModal = document.getElementById('review-overdue-modal');
  const reviewNowBtn = document.getElementById('deadline-review-now-btn');
  const closeReviewModalBtn = document.getElementById('close-review-overdue-modal');
  const closeReviewModalBottomBtn = document.getElementById('close-review-overdue-modal-bottom');
  const reviewFilterTableBtn = document.getElementById('review-modal-filter-table-btn');
  const reviewEscalateAllBtn = document.getElementById('review-modal-escalate-all-btn');
  const downloadOverdueReportBtn = document.getElementById('download-overdue-report-btn');

  const addObligationModal = document.getElementById('add-obligation-modal');
  const addObligationBtn = document.getElementById('add-obligation-btn');
  const closeAddObligationBtn = document.getElementById('close-add-obligation-modal');
  const cancelAddObligationBtn = document.getElementById('cancel-add-obligation-btn');
  const addObligationForm = document.getElementById('add-obligation-form');

  const deadlinesTableBody = document.getElementById('deadlines-table-body');
  const deadlineSearchInput = document.getElementById('deadline-search-input');
  const deadlineStatusFilter = document.getElementById('deadline-status-filter');
  const deadlineTypeFilter = document.getElementById('deadline-type-filter');

  const overdueCountEl = document.getElementById('deadline-overdue-count');
  const dueWeekCountEl = document.getElementById('deadline-due-week-count');
  const upcomingCountEl = document.getElementById('deadline-upcoming-count');
  const reviewModalBadge = document.getElementById('review-modal-badge');

  // --- REVIEW NOW MODAL LOGIC ---
  function openReviewModal() {
    if (!reviewOverdueModal) return;
    reviewOverdueModal.classList.remove('hidden');
    reviewOverdueModal.classList.add('flex');
    document.body.style.overflow = 'hidden';
    showTraceToast('Review Active', 'Inspecting 3 critical overdue compliance obligations.', 'warning');
  }

  function closeReviewModal() {
    if (!reviewOverdueModal) return;
    reviewOverdueModal.classList.add('hidden');
    reviewOverdueModal.classList.remove('flex');
    document.body.style.overflow = '';
  }

  reviewNowBtn?.addEventListener('click', (e) => {
    e.preventDefault();
    openReviewModal();
  });

  closeReviewModalBtn?.addEventListener('click', closeReviewModal);
  closeReviewModalBottomBtn?.addEventListener('click', closeReviewModal);

  reviewOverdueModal?.addEventListener('click', (e) => {
    if (e.target === reviewOverdueModal) closeReviewModal();
  });

  // Filter Table to Overdue from inside Review Modal
  reviewFilterTableBtn?.addEventListener('click', () => {
    closeReviewModal();
    if (deadlineStatusFilter) {
      deadlineStatusFilter.value = 'overdue';
      filterDeadlinesTable();
    }
    deadlinesTableBody?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    showTraceToast('Filter Applied', 'Filtered table view to show all overdue obligations.', 'filter_list');
  });

  // Escalate All from Review Modal
  reviewEscalateAllBtn?.addEventListener('click', () => {
    reviewEscalateAllBtn.disabled = true;
    reviewEscalateAllBtn.innerHTML = '<span class="material-symbols-outlined text-[16px]">check</span> Escalated to CISO';
    reviewEscalateAllBtn.classList.replace('bg-error', 'bg-primary');

    const warningBadges = reviewOverdueModal?.querySelectorAll('.text-error.font-semibold');
    warningBadges?.forEach(b => {
      b.textContent = 'P1 Escalation Sent to Legal & CISO';
      b.classList.replace('text-error', 'text-primary');
    });

    showTraceToast('Emergency Escalation Dispatched', 'Urgent CISO notice transmitted for all 3 breach obligations with audit citations.', 'campaign', 5000);
  });

  // Download Breach Summary CSV
  downloadOverdueReportBtn?.addEventListener('click', () => {
    if (typeof window.traceApiRequest === 'function') {
      window.traceApiRequest('/firebase/reports', {
        method: 'POST',
        body: JSON.stringify({
          report_id: 'report_breach_' + Date.now(),
          title: 'Breach Summary Report (CSV)',
          description: 'Automated overdue obligations summary.',
          status: 'GENERATED',
          risk_score: 91,
          conflict_confidence: 0.98,
          priority: 'HIGH',
          findings: []
        })
      }).catch(console.error);
    }
    const rows = [
      ['Obligation ID', 'Title', 'Type', 'Source', 'Clause', 'Owner', 'Due Date', 'Status', 'Penalty Exposure'],
      ['OBL-882', 'CERT-In Quarterly Audit Submission', 'Statutory', 'CERT-In Directions 2022', 'Section 70B', 'R. Chandra', '2026-09-15', '4 days overdue', 'IT Act Penalty up to 1 Crore'],
      ['OBL-441', 'Vendor X NDA Renewal', 'Contractual', 'Vendor X NDA', 'Clause 12.1', 'J. Doe', '2026-09-17', '2 days overdue', 'ML Weight IP Exposure'],
      ['OBL-912', 'CloudHost SLA Outage & Credit Filing', 'Contractual SLA', 'CloudHost Infra MSA', 'Clause 8.2', 'A. Mercer', '2026-09-12', '7 days overdue', '$5,000 Service Credit Waiver']
    ];
    const csvContent = rows.map(r => r.map(c => `"${c}"`).join(',')).join('\n');
    triggerDownload('trace_overdue_obligations_breach_report.csv', csvContent, 'text/csv');
    showTraceToast('Breach Audit Exported', 'Downloaded trace_overdue_obligations_breach_report.csv.', 'file_download');
  });

  // Action Buttons inside Overdue Cards (Escalate, Extension, Mark Complete)
  reviewOverdueModal?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const action = btn.getAttribute('data-action');
    const target = btn.getAttribute('data-target') || 'Obligation';
    const card = btn.closest('[id^="overdue-card-"]');

    if (action === 'escalate') {
      btn.disabled = true;
      btn.innerHTML = '<span class="material-symbols-outlined text-[14px]">check</span> Escalated';
      btn.classList.replace('text-error', 'text-primary');
      btn.classList.replace('border-error', 'border-primary');
      showTraceToast('Escalated', `Priority notice dispatched to executive legal counsel for ${target}.`, 'priority_high');
    } else if (action === 'extend') {
      btn.disabled = true;
      btn.innerHTML = '<span class="material-symbols-outlined text-[14px]">event_available</span> Extended';
      if (card) {
        card.classList.replace('border-error/30', 'border-outline-variant/40');
        card.classList.replace('bg-error-container/10', 'bg-surface-container-low/50');
      }
      // Decrement overdue counter
      if (overdueCountEl) {
        const cur = parseInt(overdueCountEl.textContent, 10) || 1;
        if (cur > 0) {
          overdueCountEl.textContent = cur - 1;
          if (reviewModalBadge) reviewModalBadge.textContent = `${cur - 1} Breaches`;
        }
      }
      if (dueWeekCountEl) {
        dueWeekCountEl.textContent = (parseInt(dueWeekCountEl.textContent, 10) || 0) + 1;
      }
      showTraceToast('Extension Granted', `Formal grace period recorded for ${target}. Recalculated due date.`, 'more_time');
    } else if (action === 'complete') {
      btn.disabled = true;
      btn.innerHTML = '<span class="material-symbols-outlined text-[14px]">task_alt</span> Done';
      if (card) {
        card.style.opacity = '0.6';
        card.style.filter = 'grayscale(0.5)';
      }
      // Decrement overdue counter
      if (overdueCountEl) {
        const cur = parseInt(overdueCountEl.textContent, 10) || 1;
        if (cur > 0) {
          overdueCountEl.textContent = cur - 1;
          if (reviewModalBadge) reviewModalBadge.textContent = `${cur - 1} Breaches`;
        }
      }
      showTraceToast('Obligation Fulfilled', `Filing confirmed for ${target}. Mapped evidence stored in audit vault.`, 'check_circle');
    }
  });

  // --- ADD OBLIGATION MODAL LOGIC ---
  function openAddObligationModal() {
    if (!addObligationModal) return;
    addObligationModal.classList.remove('hidden');
    addObligationModal.classList.add('flex');
    document.body.style.overflow = 'hidden';

    // Set default due date to 14 days ahead
    const dateInput = document.getElementById('new-obl-due-date');
    if (dateInput && !dateInput.value) {
      const d = new Date();
      d.setDate(d.getDate() + 14);
      dateInput.value = d.toISOString().split('T')[0];
    }
  }

  function closeAddObligationModal() {
    if (!addObligationModal) return;
    addObligationModal.classList.add('hidden');
    addObligationModal.classList.remove('flex');
    document.body.style.overflow = '';
  }

  addObligationBtn?.addEventListener('click', (e) => {
    e.preventDefault();
    openAddObligationModal();
  });

  closeAddObligationBtn?.addEventListener('click', closeAddObligationModal);
  cancelAddObligationBtn?.addEventListener('click', closeAddObligationModal);

  addObligationModal?.addEventListener('click', (e) => {
    if (e.target === addObligationModal) closeAddObligationModal();
  });

  // Handle Add Obligation Form Submission
  addObligationForm?.addEventListener('submit', (e) => {
    e.preventDefault();

    const title = document.getElementById('new-obl-title')?.value?.trim();
    const type = document.getElementById('new-obl-type')?.value || 'Contractual';
    const source = document.getElementById('new-obl-source')?.value || 'Master Agreement';
    const clause = document.getElementById('new-obl-clause')?.value?.trim() || 'General Compliance';
    const ownerRaw = document.getElementById('new-obl-owner')?.value || 'R. Chandra|RC';
    const [ownerName, ownerInitials] = ownerRaw.split('|');
    const dueDateVal = document.getElementById('new-obl-due-date')?.value;
    const sla = document.getElementById('new-obl-sla')?.value || '24-Hour SLA';
    const severity = document.getElementById('new-obl-severity')?.value || 'High';
    const notes = document.getElementById('new-obl-notes')?.value?.trim();

    if (!title || !dueDateVal) {
      alert('Please fill in required fields: Obligation Title and Due Date.');
      return;
    }

    // Format Due Date
    const dueDateObj = new Date(dueDateVal);
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const formattedDate = `${dueDateObj.getDate().toString().padStart(2, '0')} ${months[dueDateObj.getMonth()]} ${dueDateObj.getFullYear()}`;

    // Calculate days remaining from today (19 Sep 2026)
    const baseDate = new Date('2026-09-19');
    const diffTime = dueDateObj.getTime() - baseDate.getTime();
    const diffDays = Math.ceil(diffTime / (1000 * 60 * 60 * 24));

    let statusText = 'Upcoming';
    let statusBadge = `
      <span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-secondary-container text-primary font-code-sm text-code-sm font-semibold text-xs">
        <span class="material-symbols-outlined text-[12px]">calendar_today</span> Upcoming
      </span>`;
    let daysLabel = `${diffDays} days left`;
    let dateColorClass = 'text-on-surface';

    if (diffDays <= 0) {
      statusText = 'Overdue';
      statusBadge = `
        <span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-error-container text-error font-code-sm text-code-sm font-semibold text-xs">
          <span class="material-symbols-outlined text-[12px]">error</span> Overdue
        </span>`;
      daysLabel = `${Math.abs(diffDays)} days overdue`;
      dateColorClass = 'text-error';
    } else if (diffDays <= 7) {
      statusText = 'Due Soon';
      statusBadge = `
        <span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full font-code-sm text-code-sm font-semibold text-xs" style="background:#fef3c7; color:#92400e">
          <span class="material-symbols-outlined text-[12px]">schedule</span> Due Soon
        </span>`;
      daysLabel = `${diffDays} days left`;
      dateColorClass = 'font-semibold" style="color:#92400e';
    }

    // Create New Table Row
    const newTr = document.createElement('tr');
    newTr.className = 'hover:bg-surface-container-low/60 transition-colors bg-primary-container/5 border-l-4 border-primary';
    newTr.innerHTML = `
      <td class="py-3.5 px-4">
        <div class="font-title-sm text-title-sm text-on-surface font-semibold flex items-center gap-2">
          <span>${title}</span>
          <span class="px-1.5 py-0.5 rounded text-[10px] font-bold ${severity === 'Critical' ? 'bg-error/10 text-error' : severity === 'High' ? 'bg-amber-100 text-amber-800' : 'bg-primary/10 text-primary'}">${severity}</span>
        </div>
        <div class="font-body-sm text-body-sm text-on-surface-variant mt-0.5">${clause} · ${sla}</div>
      </td>
      <td class="py-3.5 px-4"><span class="font-code-sm text-code-sm text-on-surface-variant font-semibold">${type}</span></td>
      <td class="py-3.5 px-4 font-body-sm text-body-sm text-on-surface-variant">${source}</td>
      <td class="py-3.5 px-4">
        <div class="flex items-center gap-1.5">
          <div class="w-6 h-6 rounded-full bg-secondary-container text-primary flex items-center justify-center font-code-sm text-[10px] font-bold shrink-0">${ownerInitials || 'JD'}</div>
          <span class="font-body-sm text-body-sm text-on-surface">${ownerName || 'J. Doe'}</span>
        </div>
      </td>
      <td class="py-3.5 px-4">
        <span class="font-code-sm text-code-sm ${dateColorClass} font-semibold">${formattedDate}</span>
        <div class="font-body-sm text-body-sm text-on-surface-variant text-xs">${daysLabel}</div>
      </td>
      <td class="py-3.5 px-4 text-center">
        ${statusBadge}
      </td>
      <td class="py-3.5 px-4 text-right">
        <button class="px-3 py-1 rounded-lg border border-outline-variant/60 text-on-surface font-title-sm text-xs hover:bg-surface-container transition-colors">Review</button>
      </td>
    `;

    // Prepend to Table
    if (deadlinesTableBody) {
      deadlinesTableBody.prepend(newTr);
    }

    // Update Counter
    if (statusText === 'Upcoming' && upcomingCountEl) {
      upcomingCountEl.textContent = (parseInt(upcomingCountEl.textContent, 10) || 0) + 1;
    } else if (statusText === 'Due Soon' && dueWeekCountEl) {
      dueWeekCountEl.textContent = (parseInt(dueWeekCountEl.textContent, 10) || 0) + 1;
    } else if (statusText === 'Overdue' && overdueCountEl) {
      overdueCountEl.textContent = (parseInt(overdueCountEl.textContent, 10) || 0) + 1;
    }

    // Reset Form & Close
    addObligationForm.reset();
    closeAddObligationModal();

    showTraceToast(
      'Obligation Created & Enforced',
      `"${title}" (${type}) registered with active ${sla} SLA monitor.`,
      'check_circle',
      4500
    );
  });

  // --- DEADLINES TABLE SEARCH & FILTERING ---
  function filterDeadlinesTable() {
    if (!deadlinesTableBody) return;
    const searchVal = (deadlineSearchInput?.value || '').toLowerCase().trim();
    const statusVal = (deadlineStatusFilter?.value || 'all').toLowerCase();
    const typeVal = (deadlineTypeFilter?.value || 'all').toLowerCase();

    const rows = deadlinesTableBody.querySelectorAll('tr');
    rows.forEach(tr => {
      const text = tr.textContent.toLowerCase();
      const matchesSearch = !searchVal || text.includes(searchVal);
      const matchesStatus = statusVal === 'all' || text.includes(statusVal);
      const matchesType = typeVal === 'all' || text.includes(typeVal);

      if (matchesSearch && matchesStatus && matchesType) {
        tr.style.display = '';
      } else {
        tr.style.display = 'none';
      }
    });
  }

  deadlineSearchInput?.addEventListener('input', filterDeadlinesTable);
  deadlineStatusFilter?.addEventListener('change', filterDeadlinesTable);
  deadlineTypeFilter?.addEventListener('change', filterDeadlinesTable);

  // Table Row Interactive Actions (Escalate, Review, Assign)
  deadlinesTableBody?.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    const btnText = btn.textContent.trim().toLowerCase();
    const tr = btn.closest('tr');
    const oblTitle = tr?.querySelector('.font-title-sm')?.textContent?.trim() || 'Obligation';

    if (btnText === 'escalate') {
      btn.textContent = 'Escalated';
      btn.className = 'px-3 py-1 rounded-lg bg-error text-on-error font-title-sm text-xs shadow-xs';
      showTraceToast('Obligation Escalated', `Breach notification dispatched for ${oblTitle}.`, 'priority_high');
    } else if (btnText === 'review') {
      btn.textContent = 'Auditing...';
      setTimeout(() => {
        btn.textContent = 'Verified';
        btn.className = 'px-3 py-1 rounded-lg border border-primary text-primary font-title-sm text-xs bg-primary/10';
      }, 700);
      showTraceToast('Compliance Check Completed', `Evidence and SLA logs verified for ${oblTitle}.`, 'verified');
    } else if (btnText === 'assign') {
      const newOwner = prompt(`Assign owner for "${oblTitle}":`, 'R. Chandra (Compliance)');
      if (newOwner) {
        const ownerSpan = tr?.querySelector('td:nth-child(4) span');
        if (ownerSpan) ownerSpan.textContent = newOwner.split(' ')[0] + '. ' + (newOwner.split(' ')[1] || '');
        showTraceToast('Owner Reassigned', `Reassigned ${oblTitle} to ${newOwner}.`, 'person');
      }
    }
  });

  // Global Escape key to close any active modal
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (reviewOverdueModal && !reviewOverdueModal.classList.contains('hidden')) closeReviewModal();
      if (addObligationModal && !addObligationModal.classList.contains('hidden')) closeAddObligationModal();
      const riskModal = document.getElementById('export-risk-dossier-modal');
      if (riskModal && !riskModal.classList.contains('hidden')) {
        riskModal.classList.add('hidden');
        riskModal.classList.remove('flex');
      }
      const shareModal = document.getElementById('share-scenario-modal');
      if (shareModal && !shareModal.classList.contains('hidden')) {
        shareModal.classList.add('hidden');
        shareModal.classList.remove('flex');
      }
    }
  });
});
