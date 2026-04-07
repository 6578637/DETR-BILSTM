<template>
  <div class="dashboard-container">
    <!-- Navigation -->
    <nav class="dashboard-nav">
      <div class="container">
        <div class="nav-content">
          <div class="nav-brand">
            <router-link to="/" class="brand-link">
              <span class="brand-icon">🚗</span>
              <span class="brand-text">基于Transform的目标跟踪与违规检测系统</span>
            </router-link>
          </div>
          
          <div class="nav-user">
            <el-dropdown @command="handleUserCommand">
              <span class="user-dropdown">
                <el-avatar :size="36" :src="user?.avatar_url" class="user-avatar">
                  {{ user?.username?.charAt(0)?.toUpperCase() }}
                </el-avatar>
                <span class="user-info">
                  <span class="user-name">{{ user?.username }}</span>
                  <span class="user-role">{{ user?.role === 'admin' ? '管理员' : '用户' }}</span>
                </span>
                <el-icon class="el-icon--right">
                  <arrow-down />
                </el-icon>
              </span>
              <template #dropdown>
                <el-dropdown-menu>
                  <el-dropdown-item command="profile">
                    <el-icon><User /></el-icon>
                    个人资料
                  </el-dropdown-item>
                  <el-dropdown-item command="settings">
                    <el-icon><Setting /></el-icon>
                    设置
                  </el-dropdown-item>
                  <el-dropdown-item divided command="logout">
                    <el-icon><SwitchButton /></el-icon>
                    退出登录
                  </el-dropdown-item>
                </el-dropdown-menu>
              </template>
            </el-dropdown>
          </div>
        </div>
      </div>
    </nav>

    <!-- Main Content -->
    <div class="dashboard-main">
      <div class="container">
        <!-- Sidebar -->
        <aside class="dashboard-sidebar">
          <div class="sidebar-header">
            <h3 class="sidebar-title">控制面板</h3>
          </div>
          
          <nav class="sidebar-menu">
            <router-link to="/dashboard" class="menu-item active">
              <el-icon><House /></el-icon>
              <span>仪表板</span>
            </router-link>
            
            <router-link to="/dashboard/video-upload" class="menu-item">
              <el-icon><Upload /></el-icon>
              <span>视频上传</span>
            </router-link>
            
            <router-link to="/dashboard/detection" class="menu-item">
              <el-icon><VideoCamera /></el-icon>
              <span>事故检测</span>
            </router-link>
            
            <router-link to="/dashboard/results" class="menu-item">
              <el-icon><Document /></el-icon>
              <span>检测结果</span>
            </router-link>
            
            <router-link to="/dashboard/reports" class="menu-item">
              <el-icon><Files /></el-icon>
              <span>分析报告</span>
            </router-link>
            
            <router-link to="/dashboard/history" class="menu-item">
              <el-icon><Clock /></el-icon>
              <span>历史记录</span>
            </router-link>
            
            <div class="menu-divider"></div>
            
            <router-link to="/dashboard/settings" class="menu-item">
              <el-icon><Setting /></el-icon>
              <span>系统设置</span>
            </router-link>
            
            <router-link to="/dashboard/help" class="menu-item">
              <el-icon><QuestionFilled /></el-icon>
              <span>帮助中心</span>
            </router-link>
          </nav>
        </aside>

        <!-- Content Area -->
        <main class="dashboard-content">
          <!-- Welcome Section -->
          <div class="welcome-section">
            <h1 class="welcome-title">欢迎回来，{{ user?.username }}！</h1>
            <p class="welcome-subtitle">开始使用基于Transform的目标跟踪与违规检测系统</p>
          </div>

          <!-- Stats Cards -->
          <div class="stats-grid">
            <div class="stat-card">
              <div class="stat-icon primary">
                <el-icon><VideoCamera /></el-icon>
              </div>
              <div class="stat-info">
                <h3 class="stat-value">12</h3>
                <p class="stat-label">已处理视频</p>
              </div>
            </div>
            
            <div class="stat-card">
              <div class="stat-icon success">
                <el-icon><Check /></el-icon>
              </div>
              <div class="stat-info">
                <h3 class="stat-value">8</h3>
                <p class="stat-label">检测成功</p>
              </div>
            </div>
            
            <div class="stat-card">
              <div class="stat-icon warning">
                <el-icon><WarningFilled /></el-icon>
              </div>
              <div class="stat-info">
                <h3 class="stat-value">3</h3>
                <p class="stat-label">事故检测</p>
              </div>
            </div>
            
            <div class="stat-card">
              <div class="stat-icon info">
                <el-icon><Files /></el-icon>
              </div>
              <div class="stat-info">
                <h3 class="stat-value">5</h3>
                <p class="stat-label">生成报告</p>
              </div>
            </div>
          </div>

          <!-- Quick Actions -->
          <div class="quick-actions-section">
            <h2 class="section-title">快速操作</h2>
            <div class="actions-grid">
              <div class="action-card" @click="goToVideoUpload">
                <div class="action-icon">
                  <el-icon><Upload /></el-icon>
                </div>
                <h3 class="action-title">上传视频</h3>
                <p class="action-description">
                  上传交通事故视频进行智能检测
                </p>
              </div>
              
              <div class="action-card" @click="goToDetection">
                <div class="action-icon">
                  <el-icon><VideoCamera /></el-icon>
                </div>
                <h3 class="action-title">实时检测</h3>
                <p class="action-description">
                  使用摄像头进行实时事故检测
                </p>
              </div>
              
              <div class="action-card" @click="goToResults">
                <div class="action-icon">
                  <el-icon><Document /></el-icon>
                </div>
                <h3 class="action-title">查看结果</h3>
                <p class="action-description">
                  查看历史检测结果和分析报告
                </p>
              </div>
              
              <div class="action-card" @click="goToSettings">
                <div class="action-icon">
                  <el-icon><Setting /></el-icon>
                </div>
                <h3 class="action-title">系统设置</h3>
                <p class="action-description">
                  配置检测参数和系统偏好
                </p>
              </div>
            </div>
          </div>

          <!-- Recent Activities -->
          <div class="recent-activities-section">
            <div class="section-header">
              <h2 class="section-title">最近活动</h2>
              <router-link to="/dashboard/history" class="view-all">
                查看全部
              </router-link>
            </div>
            
            <div class="activities-list">
              <div class="activity-item">
                <div class="activity-icon success">
                  <el-icon><Check /></el-icon>
                </div>
                <div class="activity-content">
                  <h4 class="activity-title">视频检测完成</h4>
                  <p class="activity-description">
                    "accident_video_001.mp4" 检测完成，发现1起交通事故
                  </p>
                  <span class="activity-time">2小时前</span>
                </div>
              </div>
              
              <div class="activity-item">
                <div class="activity-icon warning">
                  <el-icon><WarningFilled /></el-icon>
                </div>
                <div class="activity-content">
                  <h4 class="activity-title">事故检测警报</h4>
                  <p class="activity-description">
                    检测到追尾事故，严重程度：中等
                  </p>
                  <span class="activity-time">5小时前</span>
                </div>
              </div>
              
              <div class="activity-item">
                <div class="activity-icon info">
                  <el-icon><Files /></el-icon>
                </div>
                <div class="activity-content">
                  <h4 class="activity-title">报告已生成</h4>
                  <p class="activity-description">
                    "accident_report_20240317.pdf" 已生成并保存
                  </p>
                  <span class="activity-time">1天前</span>
                </div>
              </div>
              
              <div class="activity-item">
                <div class="activity-icon primary">
                  <el-icon><Upload /></el-icon>
                </div>
                <div class="activity-content">
                  <h4 class="activity-title">视频上传成功</h4>
                  <p class="activity-description">
                    "traffic_video_003.mp4" 上传成功，开始检测
                  </p>
                  <span class="activity-time">2天前</span>
                </div>
              </div>
            </div>
          </div>
        </main>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { 
  User, Setting, SwitchButton, ArrowDown,
  House, Upload, VideoCamera, Document,
  Files, Clock, QuestionFilled, Check,
  WarningFilled
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'

const router = useRouter()
const authStore = useAuthStore()

const user = computed(() => authStore.user)

const handleUserCommand = async (command) => {
  switch (command) {
    case 'profile':
      router.push('/dashboard/profile')
      break
    case 'settings':
      router.push('/dashboard/settings')
      break
    case 'logout':
      await handleLogout()
      break
  }
}

const handleLogout = async () => {
  try {
    await ElMessageBox.confirm(
      '确定要退出登录吗？',
      '提示',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )
    
    await authStore.logout()
    ElMessage.success('已退出登录')
  } catch (error) {
    // User cancelled
  }
}

const goToVideoUpload = () => {
  router.push('/dashboard/video-upload')
}

const goToDetection = () => {
  router.push('/dashboard/detection')
}

const goToResults = () => {
  router.push('/dashboard/results')
}

const goToSettings = () => {
  router.push('/dashboard/settings')
}
</script>

<style lang="scss" scoped>
.dashboard-container {
  min-height: 100vh;
  background: #f5f7fa;
}

// Navigation
.dashboard-nav {
  background: white;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  position: sticky;
  top: 0;
  z-index: 1000;
}

.nav-content {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 64px;
}

.nav-brand {
  .brand-link {
    display: flex;
    align-items: center;
    text-decoration: none;
    color: #303133;
    font-weight: 600;
    font-size: 18px;
    
    .brand-icon {
      font-size: 24px;
      margin-right: 8px;
    }
    
    .brand-text {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
  }
}

.user-dropdown {
  display: flex;
  align-items: center;
  cursor: pointer;
  padding: 8px 12px;
  border-radius: 8px;
  transition: background 0.3s;
  
  &:hover {
    background: #f5f7fa;
  }
  
  .user-avatar {
    margin-right: 12px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  
  .user-info {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
  }
  
  .user-name {
    font-weight: 500;
    color: #303133;
    font-size: 14px;
  }
  
  .user-role {
    font-size: 12px;
    color: #909399;
    margin-top: 2px;
  }
}

// Main Content
.dashboard-main {
  padding: 24px 0;
  
  .container {
    display: flex;
    gap: 24px;
  }
}

// Sidebar
.dashboard-sidebar {
  width: 240px;
  flex-shrink: 0;
  background: white;
  border-radius: 12px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  padding: 24px 0;
}

.sidebar-header {
  padding: 0 24px 24px;
  border-bottom: 1px solid #ebeef5;
}

.sidebar-title {
  font-size: 18px;
  font-weight: 600;
  color: #303133;
  margin: 0;
}

.sidebar-menu {
  padding: 16px 0;
}

.menu-item {
  display: flex;
  align-items: center;
  padding: 12px 24px;
  text-decoration: none;
  color: #606266;
  transition: all 0.3s;
  border-left: 3px solid transparent;
  
  &:hover {
    background: #f5f7fa;
    color: #409eff;
  }
  
  &.active {
    background: #ecf5ff;
    color: #409eff;
    border-left-color: #409eff;
  }
  
  .el-icon {
    margin-right: 12px;
    font-size: 18px;
  }
  
  span {
    font-weight: 500;
    font-size: 14px;
  }
}

.menu-divider {
  height: 1px;
  background: #ebeef5;
  margin: 16px 24px;
}

// Content Area
.dashboard-content {
  flex: 1;
  min-width: 0;
}

.welcome-section {
  background: white;
  border-radius: 12px;
  padding: 32px;
  margin-bottom: 24px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.welcome-title {
  font-size: 28px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 8px;
}

.welcome-subtitle {
  font-size: 16px;
  color: #909399;
  margin: 0;
}

// Stats Cards
.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 24px;
  margin-bottom: 24px;
}

.stat-card {
  background: white;
  border-radius: 12px;
  padding: 24px;
  display: flex;
  align-items: center;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  transition: transform 0.3s;
  
  &:hover {
    transform: translateY(-4px);
  }
}

.stat-icon {
  width: 56px;
  height: 56px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-right: 16px;
  
  .el-icon {
    font-size: 24px;
    color: white;
  }
  
  &.primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  
  &.success {
    background: linear-gradient(135deg, #67c23a 0%, #85ce61 100%);
  }
  
  &.warning {
    background: linear-gradient(135deg, #e6a23c 0%, #ebb563 100%);
  }
  
  &.info {
    background: linear-gradient(135deg, #409eff 0%, #66b1ff 100%);
  }
}

.stat-info {
  flex: 1;
}

.stat-value {
  font-size: 28px;
  font-weight: 600;
  color: #303133;
  margin: 0 0 4px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin: 0;
}

// Quick Actions
.quick-actions-section {
  background: white;
  border-radius: 12px;
  padding: 32px;
  margin-bottom: 24px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.section-title {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 24px;
}

.actions-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 24px;
}

.action-card {
  background: #f9fafc;
  border-radius: 12px;
  padding: 24px;
  text-align: center;
  cursor: pointer;
  transition: all 0.3s;
  
  &:hover {
    background: #f0f2f5;
    transform: translateY(-4px);
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
  }
  
  .action-icon {
    width: 56px;
    height: 56px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 16px;
    
    .el-icon {
      font-size: 24px;
      color: white;
    }
  }
  
  .action-title {
    font-size: 16px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 8px;
  }
  
  .action-description {
    font-size: 14px;
    color: #606266;
    line-height: 1.6;
    margin: 0;
  }
}

// Recent Activities
.recent-activities-section {
  background: white;
  border-radius: 12px;
  padding: 32px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.section-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 24px;
}

.view-all {
  color: #409eff;
  text-decoration: none;
  font-size: 14px;
  font-weight: 500;
  
  &:hover {
    color: #66b1ff;
    text-decoration: underline;
  }
}

.activities-list {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.activity-item {
  display: flex;
  align-items: flex-start;
  padding: 16px;
  border-radius: 8px;
  background: #f9fafc;
  transition: background 0.3s;
  
  &:hover {
    background: #f0f2f5;
  }
}

.activity-icon {
  width: 40px;
  height: 40px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-right: 16px;
  flex-shrink: 0;
  
  .el-icon {
    font-size: 20px;
    color: white;
  }
  
  &.success {
    background: linear-gradient(135deg, #67c23a 0%, #85ce61 100%);
  }
  
  &.warning {
    background: linear-gradient(135deg, #e6a23c 0%, #ebb563 100%);
  }
  
  &.info {
    background: linear-gradient(135deg, #409eff 0%, #66b1ff 100%);
  }
  
  &.primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
}

.activity-content {
  flex: 1;
}

.activity-title {
  font-size: 16px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 4px;
}

.activity-description {
  font-size: 14px;
  color: #606266;
  line-height: 1.6;
  margin-bottom: 8px;
}

.activity-time {
  font-size: 12px;
  color: #909399;
}

// Responsive design
@media (max-width: 1024px) {
  .dashboard-main .container {
    flex-direction: column;
  }
  
  .dashboard-sidebar {
    width: 100%;
    margin-bottom: 24px;
  }
  
  .sidebar-menu {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    
    .menu-item {
      flex: 1;
      min-width: 120px;
      justify-content: center;
      border-left: none;
      border-bottom: 3px solid transparent;
      
      &.active {
        border-left: none;
        border-bottom-color: #409eff;
      }
    }
  }
}

@media (max-width: 768px) {
  .stats-grid,
  .actions-grid {
    grid-template-columns: repeat(2, 1fr);
  }
  
  .nav-content {
    flex-direction: column;
    height: auto;
    padding: 16px 0;
  }
  
  .nav-user {
    margin-top: 16px;
  }
}

@media (max-width: 480px) {
  .stats-grid,
  .actions-grid {
    grid-template-columns: 1fr;
  }
  
  .welcome-title {
    font-size: 24px;
  }
  
  .welcome-section,
  .quick-actions-section,
  .recent-activities-section {
    padding: 24px 16px;
  }
}
