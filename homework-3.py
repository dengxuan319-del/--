# -*- coding: utf-8 -*-
import pygame
import sys
import random

# 配置参数
BLOCK_SIZE = 20
WIDTH, HEIGHT = 600, 400
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)

class Snake:
	def __init__(self):
		self.body = [(100, 100), (80, 100), (60, 100)]
		self.direction = 'RIGHT'

	def move(self):
		x, y = self.body[0]
		if self.direction == 'UP':
			y -= BLOCK_SIZE
		elif self.direction == 'DOWN':
			y += BLOCK_SIZE
		elif self.direction == 'LEFT':
			x -= BLOCK_SIZE
		elif self.direction == 'RIGHT':
			x += BLOCK_SIZE
		new_head = (x, y)
		self.body = [new_head] + self.body[:-1]

	def grow(self):
		self.body.append(self.body[-1])

	def change_direction(self, dir):
		# 防止反向
		opposites = {'UP':'DOWN', 'DOWN':'UP', 'LEFT':'RIGHT', 'RIGHT':'LEFT'}
		if dir != opposites.get(self.direction):
			self.direction = dir

	def check_collision(self):
		head = self.body[0]
		# 撞墙
		if not (0 <= head[0] < WIDTH and 0 <= head[1] < HEIGHT):
			return True
		# 撞自己
		if head in self.body[1:]:
			return True
		return False

class Food:
	def __init__(self):
		self.position = self.random_position()

	def random_position(self):
		x = random.randrange(0, WIDTH, BLOCK_SIZE)
		y = random.randrange(0, HEIGHT, BLOCK_SIZE)
		return (x, y)

	def respawn(self, snake_body):
		while True:
			pos = self.random_position()
			if pos not in snake_body:
				self.position = pos
				break

class Game:
	def __init__(self):
		pygame.init()
		self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
		pygame.display.set_caption('贪吃蛇')
		self.clock = pygame.time.Clock()
		self.snake = Snake()
		self.food = Food()
		self.score = 0

	def run(self):
		while True:
			for event in pygame.event.get():
				if event.type == pygame.QUIT:
					pygame.quit()
					sys.exit()
				elif event.type == pygame.KEYDOWN:
					if event.key == pygame.K_UP:
						self.snake.change_direction('UP')
					elif event.key == pygame.K_DOWN:
						self.snake.change_direction('DOWN')
					elif event.key == pygame.K_LEFT:
						self.snake.change_direction('LEFT')
					elif event.key == pygame.K_RIGHT:
						self.snake.change_direction('RIGHT')

			self.snake.move()
			# 吃到食物
			if self.snake.body[0] == self.food.position:
				self.snake.grow()
				self.food.respawn(self.snake.body)
				self.score += 1

			# 检查碰撞
			if self.snake.check_collision():
				print(f"游戏结束，得分：{self.score}")
				pygame.quit()
				sys.exit()

			self.screen.fill(BLACK)
			# 画蛇
			for pos in self.snake.body:
				pygame.draw.rect(self.screen, GREEN, (*pos, BLOCK_SIZE, BLOCK_SIZE))
			# 画食物
			pygame.draw.rect(self.screen, RED, (*self.food.position, BLOCK_SIZE, BLOCK_SIZE))
			# 显示分数
			font = pygame.font.SysFont(None, 36)
			score_surf = font.render(f"得分: {self.score}", True, WHITE)
			self.screen.blit(score_surf, (10, 10))

			pygame.display.flip()
			self.clock.tick(10)

if __name__ == "__main__":
	Game().run()
