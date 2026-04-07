<template>
  <div class="home-container">
    <!-- Navigation Bar -->
    <nav class="navbar">
      <div class="container">
        <div class="navbar-content">
          <div class="navbar-brand">
            <router-link to="/" class="brand-link">
              <span class="brand-icon">🚗</span>
              <span class="brand-text">基于Transform的目标跟踪与违规检测系统</span>
            </router-link>
          </div>
          
          <div class="navbar-menu">
            <router-link to="/" class="nav-link active">首页</router-link>
            <router-link to="/features" class="nav-link">功能</router-link>
            <router-link to="/about" class="nav-link">关于</router-link>
          </div>
          
          <div class="navbar-actions">
            <template v-if="!isAuthenticated">
              <router-link to="/login" class="btn btn-outline">
                登录
              </router-link>
              <router-link to="/register" class="btn btn-primary">
                注册
              </router-link>
            </template>
            <template v-else>
              <el-dropdown @command="handleUserCommand">
                <span class="user-dropdown">
                  <el-avatar :size="32" :src="user?.avatar_url" class="user-avatar">
                    {{ user?.username?.charAt(0)?.toUpperCase() }}
                  </el-avatar>
                  <span class="user-name">{{ user?.username }}</span>
                  <el-icon class="el-icon--right">
                    <arrow-down />
                  </el-icon>
                </span>
                <template #dropdown>
                  <el-dropdown-menu>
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
            </template>
          </div>
        </div>
      </div>
    </nav>

    <!-- Hero Section -->
    <section class="hero-section">
      <div class="container">
        <div class="hero-content">
          <h1 class="hero-title">
            基于Transform的<br>
            目标跟踪与违规检测系统
          </h1>
          <p class="hero-description">
            利用先进的深度学习技术，实现对目标的智能跟踪和违规行为检测。
            上传视频即可自动识别目标、分析违规行为，并提供详细的检测报告。
          </p>
          <div class="hero-actions">
            <router-link 
              v-if="isAuthenticated" 
              to="/dashboard" 
              class="btn btn-primary btn-large"
            >
              开始检测
            </router-link>
            <router-link 
              v-else 
              to="/register" 
              class="btn btn-primary btn-large"
            >
              免费试用
            </router-link>
            <router-link to="/features" class="btn btn-outline btn-large">
              了解更多
            </router-link>
          </div>
        </div>
        <div class="hero-image">
          <div class="video-carousel">
            <div class="video-container" :class="{ 'fade-out': isTransitioning }">
              <video 
                :key="currentVideoIndex"
                ref="videoPlayer"
                :src="currentVideoSrc"
                autoplay
                muted
                playsinline
                preload="metadata"
                crossorigin="anonymous"
                @loadeddata="onVideoLoaded"
                @error="onVideoError"
                @ended="playNextVideo"
                class="demo-video"
              ></video>
            </div>
            <div class="video-indicators">
              <span 
                v-for="(video, index) in videos" 
                :key="index"
                class="indicator"
                :class="{ active: currentVideoIndex === index }"
              ></span>
            </div>
            <p class="video-description">视频检测演示 - {{ currentVideoName }}</p>
          </div>
        </div>
      </div>
    </section>

    <!-- Features Section -->
    <section class="features-section">
      <div class="container">
        <h2 class="section-title">核心功能</h2>
        <p class="section-subtitle">我们提供全面的交通事故智能判定解决方案</p>
        
        <div class="features-grid">
          <div class="feature-card">
            <div class="feature-icon">
              <el-icon><VideoCamera /></el-icon>
            </div>
            <h3 class="feature-title">视频检测</h3>
            <p class="feature-description">
              支持上传MP4、MOV、AVI等格式视频，自动进行交通事故检测
            </p>
          </div>
          
          <div class="feature-card">
            <div class="feature-icon">
              <el-icon><Cpu /></el-icon>
            </div>
            <h3 class="feature-title">多模型选择</h3>
            <p class="feature-description">
              提供DETR、YOLO等多种目标检测模型，可根据需求选择最适合的模型
            </p>
          </div>
          
          <div class="feature-card">
            <div class="feature-icon">
              <el-icon><TrendCharts /></el-icon>
            </div>
            <h3 class="feature-title">智能分析</h3>
            <p class="feature-description">
              基于BiLSTM的行为分析模型，准确判定事故类型和严重程度
            </p>
          </div>
          
          <div class="feature-card">
            <div class="feature-icon">
              <el-icon><Document /></el-icon>
            </div>
            <h3 class="feature-title">详细报告</h3>
            <p class="feature-description">
              生成包含事故时间、位置、车辆信息、责任判定的完整报告
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- How It Works Section -->
    <section class="works-section">
      <div class="container">
        <h2 class="section-title">工作原理</h2>
        <p class="section-subtitle">简单三步，完成交通事故智能判定</p>
        
        <div class="works-steps">
          <div class="step">
            <div class="step-number">1</div>
            <h3 class="step-title">上传视频</h3>
            <p class="step-description">
              上传交通事故相关视频文件，系统支持多种视频格式
            </p>
          </div>
          
          <div class="step">
            <div class="step-number">2</div>
            <h3 class="step-title">智能检测</h3>
            <p class="step-description">
              系统自动进行目标检测和行为分析，识别事故车辆和异常行为
            </p>
          </div>
          
          <div class="step">
            <div class="step-number">3</div>
            <h3 class="step-title">获取结果</h3>
            <p class="step-description">
              查看检测结果、分析报告，并可下载处理后的视频和报告
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- Footer -->
    <footer class="footer">
      <div class="container">
        <div class="footer-content">
          <div class="footer-section">
            <h3 class="footer-title">基于Transform的目标跟踪与违规检测系统</h3>
            <p class="footer-description">
              基于先进的深度学习技术，为目标跟踪和违规检测提供智能解决方案
            </p>
          </div>
          
          <div class="footer-section">
            <h4 class="footer-subtitle">快速链接</h4>
            <ul class="footer-links">
              <li><router-link to="/">首页</router-link></li>
              <li><router-link to="/features">功能</router-link></li>
              <li><router-link to="/about">关于我们</router-link></li>
            </ul>
          </div>
          
          <div class="footer-section">
            <h4 class="footer-subtitle">技术支持</h4>
            <ul class="footer-links">
              <li><router-link to="/help">帮助中心</router-link></li>
              <li><router-link to="/docs">文档</router-link></li>
              <li><router-link to="/api">API接口</router-link></li>
              <li><router-link to="/status">系统状态</router-link></li>
            </ul>
          </div>
          
        </div>
        
        <div class="footer-bottom">
          <p>&copy; 2026 基于Transform的目标跟踪与违规检测系统. 保留所有权利.</p>
        </div>
      </div>
    </footer>
  </div>
</template>

<script setup>
import { computed, ref, onMounted, onUnmounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { 
  User, Setting, SwitchButton, VideoCamera, 
  Cpu, TrendCharts, Document, Message, 
  Phone, Location, ArrowDown
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'

const router = useRouter()
const authStore = useAuthStore()

const isAuthenticated = computed(() => authStore.isAuthenticated)
const user = computed(() => authStore.user)

// Video carousel logic
const videos = ref([
  { name: '交通事故检测示例1', src: '/pictures/1111_converted.mp4' },
  { name: '交通事故检测示例2', src: '/pictures/2222_converted.mp4' },
  { name: '交通事故检测示例3', src: '/pictures/1111_converted2.mp4' },
  { name: '交通事故检测示例4', src: '/pictures/22222_converted.mp4' }
])

const currentVideoIndex = ref(0)
const isTransitioning = ref(false)
const videoPlayer = ref(null)
const autoPlayInterval = ref(null)

const currentVideoSrc = computed(() => videos.value[currentVideoIndex.value].src)
const currentVideoName = computed(() => videos.value[currentVideoIndex.value].name)

const switchVideo = (index) => {
  if (index === currentVideoIndex.value) return
  
  isTransitioning.value = true
  setTimeout(() => {
    currentVideoIndex.value = index
    setTimeout(() => {
      isTransitioning.value = false
    }, 50)
  }, 300)
}

const playNextVideo = () => {
  const nextIndex = (currentVideoIndex.value + 1) % videos.value.length
  switchVideo(nextIndex)
}

const onVideoLoaded = () => {
  console.log('Video loaded successfully:', currentVideoSrc.value)
  if (videoPlayer.value) {
    videoPlayer.value.play().catch(e => {
      console.log('Autoplay prevented:', e)
    })
  }
}

const onVideoError = (e) => {
  console.error('Video error:', e)
  console.error('Video error details:', videoPlayer.value?.error)
}

const startAutoPlay = () => {
  stopAutoPlay()
  autoPlayInterval.value = setInterval(() => {
    playNextVideo()
  }, 8000) // Switch every 8 seconds
}

const stopAutoPlay = () => {
  if (autoPlayInterval.value) {
    clearInterval(autoPlayInterval.value)
    autoPlayInterval.value = null
  }
}

onMounted(() => {
  startAutoPlay()
})

onUnmounted(() => {
  stopAutoPlay()
})

const handleUserCommand = async (command) => {
  switch (command) {
    case 'settings':
      router.push('/settings')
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
</script>

<style lang="scss" scoped>
.home-container {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

// Navigation
.navbar {
  background: white;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  position: sticky;
  top: 0;
  z-index: 1000;
}

.navbar-content {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 64px;
}

.navbar-brand {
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

.navbar-menu {
  display: flex;
  gap: 32px;
  
  .nav-link {
    text-decoration: none;
    color: #606266;
    font-weight: 500;
    padding: 8px 0;
    position: relative;
    transition: color 0.3s;
    
    &:hover {
      color: #409eff;
    }
    
    &.active {
      color: #409eff;
      
      &::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: #409eff;
        border-radius: 1px;
      }
    }
  }
}

.navbar-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}

.btn {
  padding: 8px 20px;
  border-radius: 6px;
  font-weight: 500;
  text-decoration: none;
  transition: all 0.3s;
  border: 1px solid transparent;
  cursor: pointer;
  
  &-outline {
    color: #409eff;
    border-color: #409eff;
    background: transparent;
    
    &:hover {
      background: #409eff;
      color: white;
    }
  }
  
  &-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    
    &:hover {
      opacity: 0.9;
      transform: translateY(-1px);
      box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
  }
  
  &-large {
    padding: 12px 32px;
    font-size: 16px;
  }
}

.user-dropdown {
  display: flex;
  align-items: center;
  cursor: pointer;
  padding: 8px;
  border-radius: 6px;
  transition: background 0.3s;
  
  &:hover {
    background: #f5f7fa;
  }
  
  .user-avatar {
    margin-right: 8px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  
  .user-name {
    font-weight: 500;
    color: #303133;
  }
}

// Hero Section
.hero-section {
  padding: 80px 0;
  background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
  
  .container {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 60px;
  }
}

.hero-content {
  flex: 1;
}

.hero-title {
  font-size: 48px;
  font-weight: 700;
  line-height: 1.2;
  color: #303133;
  margin-bottom: 24px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.hero-description {
  font-size: 18px;
  line-height: 1.6;
  color: #606266;
  margin-bottom: 40px;
  max-width: 600px;
}

.hero-actions {
  display: flex;
  gap: 16px;
}

.hero-image {
  flex: 1;
  display: flex;
  justify-content: center;
}

.video-carousel {
  width: 400px;
  max-width: 100%;
}

.video-container {
  width: 100%;
  height: 300px;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.1);
  position: relative;
  background: #000;
  transition: opacity 0.3s ease;
}

.video-container.fade-out {
  opacity: 0.3;
}

.demo-video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.video-indicators {
  display: flex;
  justify-content: center;
  gap: 8px;
  margin: 16px 0;
}

.indicator {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #dcdfe6;
  cursor: default;
  transition: all 0.3s ease;
}

.indicator.active {
  background: #409eff;
  transform: scale(1.2);
}

.video-description {
  text-align: center;
  color: #909399;
  font-size: 14px;
  margin: 0;
  font-weight: 500;
}

// Features Section
.features-section {
  padding: 80px 0;
  background: white;
}

.section-title {
  text-align: center;
  font-size: 36px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 16px;
}

.section-subtitle {
  text-align: center;
  font-size: 18px;
  color: #909399;
  margin-bottom: 60px;
}

.features-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 32px;
}

.feature-card {
  background: #f9fafc;
  border-radius: 12px;
  padding: 32px;
  text-align: center;
  transition: transform 0.3s, box-shadow 0.3s;
  
  &:hover {
    transform: translateY(-8px);
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
  }
}

.feature-icon {
  width: 64px;
  height: 64px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 24px;
  
  .el-icon {
    font-size: 28px;
    color: white;
  }
}

.feature-title {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 12px;
}

.feature-description {
  font-size: 14px;
  color: #606266;
  line-height: 1.6;
}

// Works Section
.works-section {
  padding: 80px 0;
  background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%);
}

.works-steps {
  display: flex;
  justify-content: center;
  gap: 60px;
  max-width: 1000px;
  margin: 0 auto;
}

.step {
  text-align: center;
  flex: 1;
}

.step-number {
  width: 60px;
  height: 60px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 24px;
  font-weight: 600;
  margin: 0 auto 24px;
}

.step-title {
  font-size: 20px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 12px;
}

.step-description {
  font-size: 14px;
  color: #606266;
  line-height: 1.6;
}

// Footer
.footer {
  background: #303133;
  color: white;
  padding: 60px 0 30px;
  margin-top: auto;
}

.footer-content {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 40px;
  margin-bottom: 40px;
}

.footer-title {
  font-size: 20px;
  font-weight: 600;
  margin-bottom: 16px;
  color: white;
}

.footer-description {
  font-size: 14px;
  color: #909399;
  line-height: 1.6;
}

.footer-subtitle {
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 16px;
  color: white;
}

.footer-links {
  list-style: none;
  padding: 0;
  margin: 0;
  
  li {
    margin-bottom: 12px;
    
    a {
      color: #909399;
      text-decoration: none;
      transition: color 0.3s;
      
      &:hover {
        color: #409eff;
      }
    }
  }
}

.footer-contact {
  list-style: none;
  padding: 0;
  margin: 0;
  
  li {
    display: flex;
    align-items: center;
    margin-bottom: 12px;
    color: #909399;
    
    .el-icon {
      margin-right: 8px;
      font-size: 16px;
    }
  }
}

.footer-bottom {
  text-align: center;
  padding-top: 30px;
  border-top: 1px solid #434343;
  
  p {
    color: #909399;
    font-size: 14px;
    margin: 0;
  }
}

// Responsive design
@media (max-width: 768px) {
  .navbar-content {
    flex-direction: column;
    height: auto;
    padding: 16px 0;
  }
  
  .navbar-menu {
    margin: 16px 0;
    gap: 16px;
  }
  
  .hero-section .container {
    flex-direction: column;
    text-align: center;
  }
  
  .hero-title {
    font-size: 32px;
  }
  
  .hero-actions {
    justify-content: center;
  }
  
  .image-placeholder {
    width: 100%;
    max-width: 400px;
  }
  
  .works-steps {
    flex-direction: column;
    gap: 40px;
  }
  
  .features-grid {
    grid-template-columns: 1fr;
  }
}
</style>
