from timeit import default_timer

import math
import numpy as np
import scipy as sp
from scipy.spatial import Delaunay
from scipy.interpolate import NearestNDInterpolator
from scipy.interpolate import LinearNDInterpolator
# from sklearn.neighbors import KNeighborsRegressor


class BoltzmannAdaptiveSampler(object):
    def __init__(self, function, points, values, kt=3.0, clip=12.0, nthreads=1):
        self.function = function        
        print(points)
        print(values)
        assert len(points) == len(values)    
        
        self.delaunay = Delaunay(points, incremental=True, qhull_options='Q0 Q12 Qc QJ')
        self.values = values
        
        self.kt = kt
        self.clip = clip
        self.nthreads = nthreads
        
        self.dims = points.shape[-1]

        self.select_runtime = 0.0
        self.function_runtime = 0.0
        self.update_runtime = 0.0
        self.total_runtime = 0.0
        
        self.controller = float(-self.dims)


    def run(self):
        run_size = min([len(self.simplices), int((10**self.controller)*len(self.simplices)/(4*self.nthreads) + 1) *
        (4*self.nthreads)])
        print(f'run_size: {run_size}, controller: {round(self.controller, 2)}')
       
        ###
        t = default_timer()
        selection = np.argpartition(self.losses, -run_size)[-run_size:]
        points = self.weighted_centers[selection]
        select_runtime = default_timer() - t
        
        ###
        t = default_timer()
        values = self.function(points)
        function_runtime = default_timer() - t
        
        ###
        t = default_timer()
        self.delaunay.add_points(points)
        self.values = np.concatenate([self.values, values])
        update_runtime = default_timer() - t
        
        ###
        total_runtime = select_runtime + function_runtime + update_runtime
        
        r = function_runtime / total_runtime; r_0 = 0.95; r_C = 1.0
        self.controller -= (r-r_0)/r_C
        
        self.select_runtime += select_runtime
        self.function_runtime += function_runtime
        self.update_runtime += update_runtime
        self.total_runtime += total_runtime
        
        print(f'select_runtime: {round(select_runtime, 2)} [s]')
        print(f'function_runtime : {round(function_runtime, 2)} [s]')
        print(f'update_runtime: {round(update_runtime, 2)} [s]')
        
        print(f'simplices: {len(self.simplices)}, points: {len(self.points)}')
        print(f'function runtime: {round(100 * self.function_runtime / self.total_runtime, 2)} [%]')


    @property
    def points(self):
        return self.delaunay.points

    @property
    def simplices(self):
        return self.delaunay.simplices

    @property
    def centers(self):
        return np.average(self.points[self.simplices], axis=1)
 
    @property
    def weighted_centers(self):
        weights = np.tile(np.linalg.norm(self.points[self.simplices] - self.centers[:,np.newaxis,:],
        axis=2)[:,:,np.newaxis], (1,1,self.dims))
        return np.average(self.points[self.simplices], axis=1, weights=weights)
 
    @property
    def delta_values(self):
        return np.clip(self.values - np.min(self.values), 0.0, self.clip)

    @property
    def boltzmann_values(self):
        return np.exp(self.delta_values / -self.kt)

    @property
    def volumes(self):
        return np.abs(np.linalg.det(self.points[self.simplices][:,1:,:] - self.points[self.simplices][:,:1,:]) /
    math.factorial(self.dims))

    @property
    def losses(self):
        losses = self.volumes * np.squeeze(np.mean(self.boltzmann_values[self.simplices], axis=1))
        return losses / np.sum(losses)

    @property
    def interpolator(self):
        # return NearestNDInterpolator(self.points, self.delta_values)
        return LinearNDInterpolator(self.points, self.delta_values)
        # interpolator = KNeighborsRegressor()
        # interpolator.fit(self.points, self.delta_values)
    
    def samples(self, size):
        selection = self.simplices[np.random.choice(len(self.simplices), size, p=self.losses)]
        weights = -np.log(np.random.random(selection.shape)) # * self.boltzmann_values[selection]
        points = np.average(self.points[selection], axis=1, weights=np.tile(weights[:,:,np.newaxis],
        (1,1,self.dims)))
    
        return points



if __name__ == '__main__':
 import itertools
 def function(xyz, wait=False):
    if wait:
        from time import sleep
        sleep_time = len(xyz)/10.0
        print(f'Sleep_time: {sleep_time}')
        sleep(sleep_time)
        
        return np.linalg.norm(xyz, axis=-1)
    
 for dim in range(2,7):
    for step in range(3,11):
        print(dim, step)
        points = np.array(list(itertools.product(np.linspace(*(0,1), step, endpoint=True), repeat=dim)))
        values = function(points,wait=True)
        t = default_timer()
        sampler = BoltzmannAdaptiveSampler(function, points, values, kt=0.1)
        print(default_timer() - t)
        t = default_timer()
        sampler.delaunay.add_points(np.random.random((100,dim)))
        print(default_timer() - t)